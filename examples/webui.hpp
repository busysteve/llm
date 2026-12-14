#pragma once

#include "json.hpp"
#include "tcp_stream.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace webui {

constexpr size_t kMaxHeaderBytes = 64u * 1024u;
constexpr size_t kMaxBodyBytes = 64u * 1024u * 1024u;

inline std::atomic<bool>& global_stop_flag() {
  static std::atomic<bool> flag{false};
  return flag;
}

inline void handle_signal(int) {
  global_stop_flag().store(true, std::memory_order_relaxed);
}

inline void install_signal_handlers() {
  global_stop_flag().store(false, std::memory_order_relaxed);
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);
}

inline std::string ascii_lower(std::string_view s) {
  std::string out(s);
  for (char& c : out) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return out;
}

inline std::string trim_ws(std::string_view s) {
  size_t a = 0;
  size_t b = s.size();
  while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
  while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
  return std::string(s.substr(a, b - a));
}

// Parses "8080", "127.0.0.1:8080", "0.0.0.0:8080", or "[::1]:8080".
inline tcp_stream::Endpoint parse_listen(std::string_view spec) {
  if (spec.empty()) throw std::runtime_error("webui");
  std::string host = "127.0.0.1";
  std::string port;
  if (spec.front() == '[') {
    const size_t close = spec.find(']');
    if (close == std::string_view::npos || close + 2 > spec.size() || spec[close + 1] != ':') {
      throw std::runtime_error("webui");
    }
    host = std::string(spec.substr(1, close - 1));
    port = std::string(spec.substr(close + 2));
  } else {
    const size_t colon = spec.rfind(':');
    if (colon == std::string_view::npos) {
      port = std::string(spec);
    } else {
      host = std::string(spec.substr(0, colon));
      port = std::string(spec.substr(colon + 1));
      if (host.empty()) host = "127.0.0.1";
    }
  }
  return tcp_stream::make_endpoint(std::move(host), std::move(port), "webui");
}

inline std::string json_escape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 2);
  out.push_back('"');
  for (unsigned char c : text) {
    if (c == '"') out += "\\\"";
    else if (c == '\\') out += "\\\\";
    else if (c == '\b') out += "\\b";
    else if (c == '\f') out += "\\f";
    else if (c == '\n') out += "\\n";
    else if (c == '\r') out += "\\r";
    else if (c == '\t') out += "\\t";
    else if (c < 0x20) {
      char buf[8];
      std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
      out += buf;
    } else {
      out.push_back(static_cast<char>(c));
    }
  }
  out.push_back('"');
  return out;
}

inline std::string json_string_array(const std::vector<std::string>& items) {
  std::string out = "[";
  for (size_t i = 0; i < items.size(); ++i) {
    if (i) out += ',';
    out += json_escape(items[i]);
  }
  out += ']';
  return out;
}

inline std::string url_decode(std::string_view s) {
  auto hex_val = [](char c) -> int {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
  };
  std::string out;
  out.reserve(s.size());
  for (size_t i = 0; i < s.size(); ++i) {
    if (s[i] == '+') {
      out.push_back(' ');
    } else if (s[i] == '%' && i + 2 < s.size()) {
      const int hi = hex_val(s[i + 1]);
      const int lo = hex_val(s[i + 2]);
      if (hi >= 0 && lo >= 0) {
        out.push_back(static_cast<char>((hi << 4) | lo));
        i += 2;
      } else {
        out.push_back(s[i]);
      }
    } else {
      out.push_back(s[i]);
    }
  }
  return out;
}

inline std::optional<std::string> query_param(std::string_view query, std::string_view key) {
  size_t pos = 0;
  while (pos < query.size()) {
    size_t amp = query.find('&', pos);
    if (amp == std::string_view::npos) amp = query.size();
    const std::string_view pair = query.substr(pos, amp - pos);
    const size_t eq = pair.find('=');
    const std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
    if (url_decode(k) == key) {
      return eq == std::string_view::npos ? std::string() : url_decode(pair.substr(eq + 1));
    }
    pos = amp + 1;
  }
  return std::nullopt;
}

// Splits optional Qwen3 (<think>...</think>) or Qwen4 (<|thought|>...<|/thought|>)
// thinking blocks out of a reply so the WebUI can render thoughts cleanly.
struct SplitReply {
  std::string thought;
  std::string content;
};

inline SplitReply split_thought_and_reply(std::string_view text) {
  auto try_tags = [&](std::string_view open, std::string_view close) -> std::optional<SplitReply> {
    const size_t cpos = text.find(close);
    if (cpos == std::string_view::npos) return std::nullopt;
    size_t start = 0;
    const size_t opos = text.find(open);
    if (opos != std::string_view::npos && opos < cpos) start = opos + open.size();
    SplitReply out;
    out.thought = trim_ws(text.substr(start, cpos - start));
    out.content = trim_ws(text.substr(cpos + close.size()));
    return out;
  };
  if (auto r = try_tags("<|thought|>", "<|/thought|>")) return *r;
  if (auto r = try_tags("<think>", "</think>")) return *r;
  return SplitReply{"", std::string(text)};
}

struct Request {
  std::string method;
  std::string path;
  std::string query;
  std::map<std::string, std::string> headers;
  std::string body;

  std::string header(std::string_view name) const {
    const auto it = headers.find(ascii_lower(name));
    return it == headers.end() ? std::string() : it->second;
  }
};

struct Response {
  int status = 200;
  std::string content_type = "application/json; charset=utf-8";
  std::string body;
  std::vector<std::pair<std::string, std::string>> headers;
};

inline const char* status_phrase(int code) {
  switch (code) {
    case 200: return "OK";
    case 204: return "No Content";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    case 413: return "Payload Too Large";
    case 431: return "Request Header Fields Too Large";
    case 500: return "Internal Server Error";
    case 503: return "Service Unavailable";
    default: return "OK";
  }
}

inline Response html_ok(std::string html) {
  Response r;
  r.status = 200;
  r.content_type = "text/html; charset=utf-8";
  r.body = std::move(html);
  return r;
}

inline Response json_ok(std::string json) {
  Response r;
  r.status = 200;
  r.content_type = "application/json; charset=utf-8";
  r.body = std::move(json);
  r.headers.emplace_back("Cache-Control", "no-store");
  return r;
}

inline Response json_error(int status, std::string_view message) {
  Response r;
  r.status = status;
  r.content_type = "application/json; charset=utf-8";
  r.body = "{\"error\":" + json_escape(message) + "}";
  r.headers.emplace_back("Cache-Control", "no-store");
  return r;
}

inline Response bytes_ok(std::string content_type, const void* data, size_t size,
                         std::vector<std::pair<std::string, std::string>> extra = {}) {
  Response r;
  r.status = 200;
  r.content_type = std::move(content_type);
  r.body.assign(reinterpret_cast<const char*>(data), size);
  r.headers = std::move(extra);
  r.headers.emplace_back("Cache-Control", "no-store");
  return r;
}

inline bool write_all_raw(int fd, const void* data, size_t size) {
  const auto* bytes = static_cast<const unsigned char*>(data);
  size_t off = 0;
  while (off < size) {
    ssize_t n;
    do {
      n = ::send(fd, bytes + off, size - off, MSG_NOSIGNAL);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

inline void send_response(int fd, const Response& resp, bool head_only) {
  std::ostringstream oss;
  oss << "HTTP/1.1 " << resp.status << ' ' << status_phrase(resp.status) << "\r\n";
  if (!resp.content_type.empty()) oss << "Content-Type: " << resp.content_type << "\r\n";
  oss << "Content-Length: " << resp.body.size() << "\r\n";
  oss << "Access-Control-Allow-Origin: *\r\n";
  oss << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n";
  oss << "Access-Control-Allow-Headers: Content-Type\r\n";
  oss << "Connection: close\r\n";
  for (const auto& h : resp.headers) {
    oss << h.first << ": " << h.second << "\r\n";
  }
  oss << "\r\n";
  const std::string hdr = oss.str();
  if (!write_all_raw(fd, hdr.data(), hdr.size())) return;
  if (!head_only && !resp.body.empty()) {
    write_all_raw(fd, resp.body.data(), resp.body.size());
  }
}

inline int read_request(int fd, Request& req) {
  std::string buf;
  char chunk[4096];
  size_t hdr_end = std::string::npos;
  while (hdr_end == std::string::npos) {
    ssize_t n;
    do {
      n = ::recv(fd, chunk, sizeof(chunk), 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return 0;
    buf.append(chunk, static_cast<size_t>(n));
    hdr_end = buf.find("\r\n\r\n");
    if (buf.size() > kMaxHeaderBytes && hdr_end == std::string::npos) return 431;
  }

  const std::string_view header_block(buf.data(), hdr_end);
  const size_t line_end = header_block.find("\r\n");
  const std::string_view req_line =
      line_end == std::string_view::npos ? header_block : header_block.substr(0, line_end);
  const size_t sp1 = req_line.find(' ');
  if (sp1 == std::string_view::npos) return 400;
  const size_t sp2 = req_line.find(' ', sp1 + 1);
  if (sp2 == std::string_view::npos) return 400;
  req.method = std::string(req_line.substr(0, sp1));
  const std::string_view target = req_line.substr(sp1 + 1, sp2 - sp1 - 1);
  const size_t q = target.find('?');
  if (q == std::string_view::npos) {
    req.path = std::string(target);
    req.query.clear();
  } else {
    req.path = std::string(target.substr(0, q));
    req.query = std::string(target.substr(q + 1));
  }

  size_t pos = line_end == std::string_view::npos ? header_block.size() : line_end + 2;
  while (pos < header_block.size()) {
    size_t next = header_block.find("\r\n", pos);
    if (next == std::string_view::npos) next = header_block.size();
    const std::string_view line = header_block.substr(pos, next - pos);
    const size_t colon = line.find(':');
    if (colon != std::string_view::npos) {
      req.headers[ascii_lower(trim_ws(line.substr(0, colon)))] = trim_ws(line.substr(colon + 1));
    }
    pos = next + 2;
  }

  size_t content_len = 0;
  const std::string cl = req.header("content-length");
  if (!cl.empty()) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(cl.c_str(), &end, 10);
    if (errno == ERANGE || end == cl.c_str() || *end != '\0') return 400;
    if (v > kMaxBodyBytes) return 413;
    content_len = static_cast<size_t>(v);
  }

  if (ascii_lower(req.header("expect")) == "100-continue") {
    const char kCont[] = "HTTP/1.1 100 Continue\r\n\r\n";
    write_all_raw(fd, kCont, sizeof(kCont) - 1);
  }

  const size_t body_start = hdr_end + 4;
  req.body.assign(buf.data() + body_start, buf.size() - body_start);
  if (req.body.size() > content_len) req.body.resize(content_len);
  while (req.body.size() < content_len) {
    const size_t want = std::min(sizeof(chunk), content_len - req.body.size());
    ssize_t n;
    do {
      n = ::recv(fd, chunk, want, 0);
    } while (n < 0 && errno == EINTR);
    if (n <= 0) return 400;
    req.body.append(chunk, static_cast<size_t>(n));
  }
  return 200;
}

class Server {
 public:
  using Handler = std::function<Response(const Request&)>;

  Server() = default;
  ~Server() { stop(); }
  Server(const Server&) = delete;
  Server& operator=(const Server&) = delete;

  void start(const std::string& host, const std::string& port, Handler handler, bool quiet = false) {
    stop();
    tcp_stream::ignore_sigpipe();
    listener_ = tcp_stream::listen_tcp(host, port, 32);
    sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getsockname(listener_.get(), reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
      if (ss.ss_family == AF_INET) {
        bound_port_ = ntohs(reinterpret_cast<sockaddr_in*>(&ss)->sin_port);
      } else if (ss.ss_family == AF_INET6) {
        bound_port_ = ntohs(reinterpret_cast<sockaddr_in6*>(&ss)->sin6_port);
      }
    }
    host_ = host;
    handler_ = std::move(handler);
    stop_.store(false, std::memory_order_relaxed);
    running_.store(true, std::memory_order_relaxed);
    if (!quiet) {
      const std::string display_host =
          host.find(':') != std::string::npos ? ("[" + host + "]") : host;
      std::fprintf(stderr, "webui: listening on http://%s:%u/\n", display_host.c_str(),
                   static_cast<unsigned>(bound_port_));
      std::fflush(stderr);
    }
    accept_thread_ = std::thread([this] { accept_loop(); });
  }

  void run_blocking(const std::string& host, const std::string& port, Handler handler) {
    install_signal_handlers();
    start(host, port, std::move(handler), /*quiet=*/false);
    while (!global_stop_flag().load(std::memory_order_relaxed) &&
           running_.load(std::memory_order_relaxed)) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    stop();
  }

  void stop() {
    stop_.store(true, std::memory_order_relaxed);
    if (accept_thread_.joinable()) accept_thread_.join();
    listener_.reset();
    // Wait for any in-flight worker threads to finish cleanly before destroying handler_.
    while (active_workers_.load(std::memory_order_acquire) > 0) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    running_.store(false, std::memory_order_relaxed);
  }

  uint16_t port() const { return bound_port_; }
  const std::string& host() const { return host_; }

 private:
  void handle_client(int raw_fd) {
    tcp_stream::OwnedFd fd(raw_fd);
    tcp_stream::set_stream_opts(fd.get());
    timeval tv{};
    tv.tv_sec = 30;
    tv.tv_usec = 0;
    ::setsockopt(fd.get(), SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    Request req;
    const int rc = read_request(fd.get(), req);
    if (rc == 0) return;
    if (rc != 200) {
      send_response(fd.get(), json_error(rc, status_phrase(rc)), false);
      return;
    }
    if (req.method == "OPTIONS") {
      Response opt;
      opt.status = 204;
      opt.content_type.clear();
      send_response(fd.get(), opt, false);
      return;
    }
    const bool head = (req.method == "HEAD");
    if (head) req.method = "GET";
    Response resp;
    try {
      resp = handler_(req);
    } catch (const std::exception& err) {
      resp = json_error(500, err.what());
    } catch (...) {
      resp = json_error(500, "internal error");
    }
    send_response(fd.get(), resp, head);
  }

  void accept_loop() {
    while (!stop_.load(std::memory_order_relaxed)) {
      pollfd pfd{};
      pfd.fd = listener_.get();
      pfd.events = POLLIN;
      const int pr = ::poll(&pfd, 1, 200);
      if (pr <= 0) continue;
      if ((pfd.revents & POLLIN) == 0) continue;
      int client = -1;
      do {
        client = ::accept(listener_.get(), nullptr, nullptr);
      } while (client < 0 && errno == EINTR);
      if (client < 0) continue;
      active_workers_.fetch_add(1, std::memory_order_acq_rel);
      std::thread([this, client] {
        handle_client(client);
        active_workers_.fetch_sub(1, std::memory_order_acq_rel);
      }).detach();
    }
  }

  tcp_stream::OwnedFd listener_;
  std::string host_;
  uint16_t bound_port_ = 0;
  Handler handler_;
  std::thread accept_thread_;
  std::atomic<bool> stop_{false};
  std::atomic<bool> running_{false};
  std::atomic<int> active_workers_{0};
};

// Minimal HTTP client helper for self-tests over loopback.
inline std::string http_request_loopback(uint16_t port, const std::string& method, const std::string& path,
                                         const std::string& body = "",
                                         const std::string& content_type = "application/json") {
  tcp_stream::OwnedFd fd = tcp_stream::connect_tcp("127.0.0.1", std::to_string(port));
  std::ostringstream req;
  req << method << ' ' << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n"
      << "Connection: close\r\n";
  if (!body.empty() || method == "POST") {
    req << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "\r\n" << body;
  const std::string wire = req.str();
  if (!write_all_raw(fd.get(), wire.data(), wire.size())) throw std::runtime_error("http");
  const std::vector<unsigned char> raw = tcp_stream::read_all(fd.get());
  return std::string(reinterpret_cast<const char*>(raw.data()), raw.size());
}

inline void self_test() {
  Server srv;
  srv.start(
      "127.0.0.1", "0",
      [](const Request& req) -> Response {
        if (req.method == "GET" && req.path == "/") return html_ok("<h1>ok</h1>");
        if (req.method == "POST" && req.path == "/api/echo") {
          const auto q = query_param(req.query, "tag").value_or("");
          return json_ok("{\"tag\":" + json_escape(q) + ",\"body\":" + json_escape(req.body) + "}");
        }
        return json_error(404, "not found");
      },
      /*quiet=*/true);
  if (srv.port() == 0) throw std::runtime_error("webui self-test port");
  const std::string r1 = http_request_loopback(srv.port(), "GET", "/");
  if (r1.find("200 OK") == std::string::npos || r1.find("<h1>ok</h1>") == std::string::npos) {
    throw std::runtime_error("webui self-test get");
  }
  const std::string r2 = http_request_loopback(srv.port(), "POST", "/api/echo?tag=hi%20there", "hello");
  if (r2.find("200 OK") == std::string::npos ||
      r2.find("{\"tag\":\"hi there\",\"body\":\"hello\"}") == std::string::npos) {
    throw std::runtime_error("webui self-test post");
  }
  const std::string r3 = http_request_loopback(srv.port(), "GET", "/missing");
  if (r3.find("404 Not Found") == std::string::npos) {
    throw std::runtime_error("webui self-test 404");
  }
  srv.stop();
}

// ---------------------------------------------------------------------------
// Shared CSS + JS snippets for zero-dependency embedded WebUI pages
// ---------------------------------------------------------------------------

inline const char* shared_css() {
  return R"CSS(
:root{
  --bg:#0d1017;--surface:#151a24;--surface2:#1c2330;--border:#273144;
  --text:#e6edf7;--muted:#90a0b8;--accent:#5b8cff;--accent2:#34d399;
  --danger:#f87171;--warn:#fbbf24;--radius:12px;--mono:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;
  --sans:system-ui,-apple-system,Segoe UI,Roboto,Ubuntu,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:var(--bg);color:var(--text);font-family:var(--sans);font-size:14px;line-height:1.5}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer;border:1px solid var(--border);background:var(--surface2);border-radius:8px;padding:7px 13px;transition:background .15s,border-color .15s,opacity .15s}
button:hover:not(:disabled){border-color:var(--accent);background:#222c3f}
button:disabled{opacity:.45;cursor:not-allowed}
button.primary{background:var(--accent);border-color:var(--accent);color:#fff;font-weight:600}
button.primary:hover:not(:disabled){background:#497af5}
button.danger{border-color:#7f1d1d;background:#3b1518;color:#fecaca}
button.danger:hover:not(:disabled){background:#551a20;border-color:var(--danger)}
button.rec{background:#dc2626;border-color:#ef4444;color:#fff;font-weight:600}
input,select,textarea{background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:7px 10px;outline:none}
input:focus,select:focus,textarea:focus{border-color:var(--accent)}
.app{display:flex;flex-direction:column;height:100vh}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:12px 18px;border-bottom:1px solid var(--border);background:var(--surface);flex-wrap:wrap}
.brand{display:flex;align-items:center;gap:10px;font-weight:700;font-size:15px}
.dot{width:9px;height:9px;border-radius:50%;background:var(--accent2);box-shadow:0 0 8px var(--accent2)}
.dot.busy{background:var(--warn);box-shadow:0 0 8px var(--warn)}
.badge{font-family:var(--mono);font-size:12px;color:var(--muted);background:var(--bg);border:1px solid var(--border);padding:3px 8px;border-radius:999px}
.badge.ok{color:var(--accent2);border-color:#1e4d3a}
.main{display:flex;flex:1;min-height:0;overflow:hidden}
aside{width:290px;flex-shrink:0;border-right:1px solid var(--border);background:var(--surface);padding:14px;overflow-y:auto;display:flex;flex-direction:column;gap:12px}
.content{flex:1;display:flex;flex-direction:column;min-width:0;min-height:0}
.field{display:flex;flex-direction:column;gap:4px}
.field label{font-size:12px;color:var(--muted);display:flex;justify-content:space-between}
.row{display:flex;gap:8px;align-items:center}
.row > *{flex:1}
.messages{flex:1;overflow-y:auto;padding:18px;display:flex;flex-direction:column;gap:14px}
.msg{max-width:820px;padding:12px 15px;border-radius:var(--radius);border:1px solid var(--border);white-space:pre-wrap;word-break:break-word}
.msg.user{align-self:flex-end;background:#1a2744;border-color:#2b4170}
.msg.assistant{align-self:flex-start;background:var(--surface);width:min(820px,100%)}
.msg .meta{font-size:11px;color:var(--muted);margin-bottom:6px;display:flex;justify-content:space-between;gap:12px;font-family:var(--mono)}
details.thought{margin-bottom:10px;background:var(--bg);border:1px solid var(--border);border-radius:8px;padding:8px 10px;font-size:12.5px;color:var(--muted)}
details.thought summary{cursor:pointer;font-weight:600;color:#b8c7de;user-select:none}
.composer{border-top:1px solid var(--border);background:var(--surface);padding:12px 18px;display:flex;gap:10px;align-items:flex-end}
.composer textarea{flex:1;resize:none;min-height:44px;max-height:180px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:var(--radius);padding:16px;display:flex;flex-direction:column;gap:12px}
.err{background:#3b1518;border:1px solid #7f1d1d;color:#fecaca;padding:9px 12px;border-radius:8px;font-size:13px;display:none}
.err.show{display:block}
.tabs{display:flex;gap:6px;flex-wrap:wrap}
.tab{background:transparent;border-color:transparent;color:var(--muted);font-weight:600}
.tab.active{background:var(--surface2);border-color:var(--border);color:var(--text)}
.dropzone{border:2px dashed var(--border);border-radius:var(--radius);padding:24px;text-align:center;color:var(--muted);cursor:pointer;transition:border-color .15s,background .15s}
.dropzone.drag{border-color:var(--accent);background:#152038;color:var(--text)}
.history-item{background:var(--bg);border:1px solid var(--border);border-radius:10px;padding:12px;display:flex;flex-direction:column;gap:8px}
audio{width:100%}
.model-item{display:flex;align-items:center;justify-content:space-between;gap:8px;padding:8px 10px;background:var(--bg);border:1px solid var(--border);border-radius:8px}
.model-item .name{font-weight:600;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.model-item .kind{font-family:var(--mono);font-size:11px;color:var(--accent2)}
@media(max-width:760px){.main{flex-direction:column}aside{width:100%;max-height:38vh;border-right:0;border-bottom:1px solid var(--border)}}
)CSS";
}

// Pure-JS 16 kHz mono PCM16 WAV recorder helper (works offline in Chromium/Firefox).
inline const char* wav_recorder_js() {
  return R"JS(
function encodeWav16k(floatBuf, srcRate) {
  const dstRate = 16000;
  let samples = floatBuf;
  if (srcRate !== dstRate) {
    const ratio = srcRate / dstRate;
    const newLen = Math.max(1, Math.round(floatBuf.length / ratio));
    samples = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const idx = i * ratio;
      const i0 = Math.floor(idx);
      const i1 = Math.min(floatBuf.length - 1, i0 + 1);
      const f = idx - i0;
      samples[i] = floatBuf[i0] * (1 - f) + floatBuf[i1] * f;
    }
  }
  const dataBytes = samples.length * 2;
  const buf = new ArrayBuffer(44 + dataBytes);
  const v = new DataView(buf);
  const w = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  w(0, 'RIFF'); v.setUint32(4, 36 + dataBytes, true); w(8, 'WAVE');
  w(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, dstRate, true); v.setUint32(28, dstRate * 2, true);
  v.setUint16(32, 2, true); v.setUint16(34, 16, true);
  w(36, 'data'); v.setUint32(40, dataBytes, true);
  let off = 44;
  for (let i = 0; i < samples.length; i++, off += 2) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    v.setInt16(off, s < 0 ? s * 0x8000 : s * 0x7FFF, true);
  }
  return new Blob([buf], { type: 'audio/wav' });
}
class MicRecorder {
  constructor() { this.active = false; this.chunks = []; this.ctx = null; this.stream = null; this.proc = null; this.src = null; }
  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    const AC = window.AudioContext || window.webkitAudioContext;
    this.ctx = new AC();
    this.src = this.ctx.createMediaStreamSource(this.stream);
    this.proc = this.ctx.createScriptProcessor(4096, 1, 1);
    this.chunks = [];
    this.proc.onaudioprocess = (e) => {
      if (!this.active) return;
      this.chunks.push(new Float32Array(e.inputBuffer.getChannelData(0)));
    };
    this.src.connect(this.proc);
    this.proc.connect(this.ctx.destination);
    this.active = true;
  }
  async stop() {
    this.active = false;
    const rate = this.ctx ? this.ctx.sampleRate : 16000;
    if (this.proc) this.proc.disconnect();
    if (this.src) this.src.disconnect();
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    if (this.ctx) await this.ctx.close();
    let total = 0;
    for (const c of this.chunks) total += c.length;
    const merged = new Float32Array(total);
    let off = 0;
    for (const c of this.chunks) { merged.set(c, off); off += c.length; }
    return encodeWav16k(merged, rate);
  }
}
)JS";
}

inline std::string chat_page_html() {
  std::string out = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>llm chat — WebUI</title><style>)HTML";
  out += shared_css();
  out += R"HTML(</style></head><body><div class="app">
<header>
  <div class="brand"><span class="dot" id="dot"></span><span>llm chat</span><span class="badge" id="modelBadge">loading...</span></div>
  <div class="row" style="flex:0 0 auto">
    <span class="badge" id="metaBadge"></span>
    <button id="resetBtn" class="danger">Reset</button>
  </div>
</header>
<div class="main">
  <aside>
    <div class="field"><label>Template</label>
      <select id="tpl">
        <option value="dialogue">dialogue (User:/Assistant:)</option>
        <option value="plain">plain</option>
        <option value="chatml">chatml</option>
        <option value="qwen">qwen</option>
        <option value="qwen2.5">qwen2.5</option>
        <option value="qwen3">qwen3</option>
        <option value="qwen4">qwen4</option>
      </select>
    </div>
    <div class="field" id="thinkWrap"><label>Thinking (Qwen3/Qwen4)</label>
      <select id="thinking"><option value="on">on</option><option value="off">off</option></select>
    </div>
    <div class="field" id="effortWrap"><label>Reasoning Effort (Qwen4)</label>
      <select id="effort"><option value="">default</option><option value="xhigh">xhigh</option><option value="high">high</option><option value="low">low</option><option value="off">off</option></select>
    </div>
    <div class="field"><label>Max New Tokens</label><input id="maxTokens" type="number" min="1" max="8192" value="128"></div>
    <div class="field"><label>Temperature</label><input id="temp" type="number" step="0.05" min="0" max="5" value="0.8"></div>
    <div class="row">
      <div class="field"><label>Top-K</label><input id="topK" type="number" min="0" value="40"></div>
      <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="0.9"></div>
    </div>
    <div class="row">
      <div class="field"><label>Repeat Penalty</label><input id="repPen" type="number" step="0.05" min="0.1" max="5" value="1.0"></div>
      <div class="field"><label>Seed</label><input id="seed" type="number" value="1"></div>
    </div>
    <div id="errBox" class="err"></div>
  </aside>
  <div class="content">
    <div class="messages" id="messages"></div>
    <div class="composer">
      <textarea id="input" rows="2" placeholder="Type a message... (Enter to send, Shift+Enter for newline)"></textarea>
      <button id="sendBtn" class="primary">Send</button>
    </div>
  </div>
</div></div>
<script>
const $ = id => document.getElementById(id);
let busy = false;
function setBusy(v){ busy=v; $('sendBtn').disabled=v; $('resetBtn').disabled=v; $('dot').className=v?'dot busy':'dot'; }
function showErr(m){ const e=$('errBox'); e.textContent=m||''; e.className=m?'err show':'err'; }
function syncTpl(){
  const t=$('tpl').value;
  $('thinkWrap').style.display=(t==='qwen3'||t==='qwen4')?'flex':'none';
  $('effortWrap').style.display=(t==='qwen4')?'flex':'none';
}
$('tpl').onchange=syncTpl;
function addMsg(role, content, thought, ms){
  const d=document.createElement('div'); d.className='msg '+role;
  const meta=document.createElement('div'); meta.className='meta';
  meta.innerHTML='<span>'+role+'</span><span>'+(ms!=null?(ms/1000).toFixed(2)+'s':'')+'</span>';
  d.appendChild(meta);
  if(thought){
    const det=document.createElement('details'); det.className='thought';
    const sum=document.createElement('summary'); sum.textContent='Thought';
    const pre=document.createElement('div'); pre.style.marginTop='6px'; pre.textContent=thought;
    det.appendChild(sum); det.appendChild(pre); d.appendChild(det);
  }
  const body=document.createElement('div'); body.textContent=content; d.appendChild(body);
  $('messages').appendChild(d); $('messages').scrollTop=$('messages').scrollHeight;
}
async function loadInfo(){
  const r=await fetch('/api/info'); const j=await r.json();
  $('modelBadge').textContent=j.model||'model';
  $('metaBadge').textContent=(j.kind||'causal')+' · ctx '+j.max_seq_len;
  $('tpl').value=j.template||'dialogue';
  $('thinking').value=j.thinking?'on':'off';
  $('effort').value=j.reasoning_effort||'';
  $('maxTokens').value=j.max_new_tokens;
  $('temp').value=j.temperature;
  $('topK').value=j.top_k;
  $('topP').value=j.top_p;
  $('repPen').value=j.repetition_penalty;
  $('seed').value=j.seed;
  syncTpl();
}
async function send(){
  if(busy) return;
  const msg=$('input').value.trim(); if(!msg) return;
  $('input').value=''; showErr(''); addMsg('user', msg); setBusy(true);
  try{
    const payload={
      message:msg, template:$('tpl').value,
      thinking:$('thinking').value==='on', reasoning_effort:$('effort').value,
      max_new_tokens:parseInt($('maxTokens').value,10),
      temperature:parseFloat($('temp').value),
      top_k:parseInt($('topK').value,10),
      top_p:parseFloat($('topP').value),
      repetition_penalty:parseFloat($('repPen').value),
      seed:parseInt($('seed').value,10)
    };
    const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'request failed');
    addMsg('assistant', j.reply, j.thought||'', j.elapsed_ms);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); $('input').focus(); }
}
$('sendBtn').onclick=send;
$('input').addEventListener('keydown', e=>{ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); send(); }});
$('resetBtn').onclick=async()=>{
  if(busy) return; showErr('');
  await fetch('/api/reset',{method:'POST'}); $('messages').innerHTML='';
};
loadInfo().catch(e=>showErr(e.message));
</script></body></html>)HTML";
  return out;
}

inline std::string whisper_page_html() {
  std::string out = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>llm whisper — WebUI</title><style>)HTML";
  out += shared_css();
  out += R"HTML(</style></head><body><div class="app">
<header>
  <div class="brand"><span class="dot" id="dot"></span><span>llm whisper</span><span class="badge" id="modelBadge">loading...</span></div>
  <span class="badge ok">Speech-to-Text</span>
</header>
<div class="main">
  <aside>
    <div class="field"><label>Language</label><input id="lang" value="en" placeholder="en, auto, fr, ..."></div>
    <div class="field"><label>Task</label>
      <select id="task"><option value="transcribe">transcribe</option><option value="translate">translate</option></select>
    </div>
    <div class="field"><label>Max New Tokens (0 = auto)</label><input id="maxTok" type="number" min="0" value="0"></div>
    <div id="errBox" class="err"></div>
  </aside>
  <div class="content" style="padding:18px;gap:14px;overflow-y:auto">
    <div class="card">
      <div class="row">
        <button id="recBtn" class="primary">Record Microphone</button>
        <input id="fileIn" type="file" accept=".wav,audio/wav" style="display:none">
        <button id="pickBtn">Upload WAV File</button>
      </div>
      <div class="dropzone" id="drop">Drop a <code>.wav</code> file here or click Record / Upload</div>
    </div>
    <div class="card" style="flex:1">
      <div style="font-weight:600">Transcripts</div>
      <div id="list" style="display:flex;flex-direction:column;gap:10px"></div>
    </div>
  </div>
</div></div>
<script>)HTML";
  out += wav_recorder_js();
  out += R"HTML(
const $ = id => document.getElementById(id);
const rec = new MicRecorder();
let busy = false;
function setBusy(v){ busy=v; $('pickBtn').disabled=v; $('dot').className=v?'dot busy':'dot'; }
function showErr(m){ const e=$('errBox'); e.textContent=m||''; e.className=m?'err show':'err'; }
async function transcribeBlob(blob, label){
  if(busy) return; showErr(''); setBusy(true);
  try{
    const qs=new URLSearchParams({language:$('lang').value||'en', task:$('task').value, max_new_tokens:$('maxTok').value||'0'});
    const r=await fetch('/api/transcribe?'+qs.toString(),{method:'POST',headers:{'Content-Type':'audio/wav'},body:blob});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'transcribe failed');
    const item=document.createElement('div'); item.className='history-item';
    const meta=document.createElement('div'); meta.className='row';
    meta.innerHTML='<span class="badge">'+label+'</span><span class="badge">'+(j.elapsed_ms/1000).toFixed(2)+'s</span>';
    const txt=document.createElement('div'); txt.style.whiteSpace='pre-wrap'; txt.textContent=j.text||'(empty)';
    const aud=document.createElement('audio'); aud.controls=true; aud.src=URL.createObjectURL(blob);
    item.appendChild(meta); item.appendChild(txt); item.appendChild(aud);
    $('list').prepend(item);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); }
}
$('recBtn').onclick=async()=>{
  showErr('');
  if(!rec.active){
    try{ await rec.start(); $('recBtn').textContent='Stop & Transcribe'; $('recBtn').className='rec'; }
    catch(e){ showErr('Microphone error: '+e.message); }
  }else{
    $('recBtn').textContent='Record Microphone'; $('recBtn').className='primary';
    const wav=await rec.stop();
    await transcribeBlob(wav, 'microphone');
  }
};
$('pickBtn').onclick=()=>$('fileIn').click();
$('fileIn').onchange=async()=>{ const f=$('fileIn').files[0]; if(f) await transcribeBlob(f, f.name); $('fileIn').value=''; };
const dz=$('drop');
dz.ondragover=e=>{ e.preventDefault(); dz.classList.add('drag'); };
dz.ondragleave=()=>dz.classList.remove('drag');
dz.ondrop=async e=>{ e.preventDefault(); dz.classList.remove('drag'); const f=e.dataTransfer.files[0]; if(f) await transcribeBlob(f, f.name); };
fetch('/api/info').then(r=>r.json()).then(j=>{
  $('modelBadge').textContent=j.model||'whisper';
  $('lang').value=j.language||'en';
  $('task').value=j.task||'transcribe';
  $('maxTok').value=j.max_new_tokens||0;
}).catch(e=>showErr(e.message));
</script></body></html>)HTML";
  return out;
}

inline std::string speech_page_html() {
  std::string out = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>llm speech — WebUI</title><style>)HTML";
  out += shared_css();
  out += R"HTML(</style></head><body><div class="app">
<header>
  <div class="brand"><span class="dot" id="dot"></span><span>llm speech</span><span class="badge" id="modelBadge">loading...</span></div>
  <span class="badge ok" id="rateBadge">Text-to-Speech</span>
</header>
<div class="main">
  <aside>
    <div id="qwenOpts" style="display:none;flex-direction:column;gap:12px">
      <div class="field"><label>Speaker</label><select id="speaker"></select></div>
      <div class="field"><label>Language</label><select id="lang"></select></div>
      <div class="field"><label>Style Instruction</label><input id="instruct" placeholder="optional tone/style"></div>
    </div>
    <div class="field"><label>Max New Tokens</label><input id="maxTokens" type="number" min="1" value="256"></div>
    <div class="field"><label>Temperature</label><input id="temp" type="number" step="0.05" min="0" value="0.0"></div>
    <div class="row">
      <div class="field"><label>Top-K</label><input id="topK" type="number" min="0" value="0"></div>
      <div class="field"><label>Top-P</label><input id="topP" type="number" step="0.05" min="0.01" max="1" value="1.0"></div>
    </div>
    <div class="row">
      <div class="field"><label>Repeat Penalty</label><input id="repPen" type="number" step="0.05" min="0.1" value="1.0"></div>
      <div class="field"><label>Seed</label><input id="seed" type="number" value="1"></div>
    </div>
    <div id="errBox" class="err"></div>
  </aside>
  <div class="content" style="padding:18px;gap:14px;overflow-y:auto">
    <div class="card">
      <textarea id="text" rows="4" placeholder="Enter text to synthesize..."></textarea>
      <div class="row"><button id="goBtn" class="primary">Synthesize</button></div>
    </div>
    <div class="card" style="flex:1">
      <div style="font-weight:600">Generated Audio</div>
      <div id="list" style="display:flex;flex-direction:column;gap:10px"></div>
    </div>
  </div>
</div></div>
<script>
const $ = id => document.getElementById(id);
let isQwen = false, busy = false;
function setBusy(v){ busy=v; $('goBtn').disabled=v; $('dot').className=v?'dot busy':'dot'; }
function showErr(m){ const e=$('errBox'); e.textContent=m||''; e.className=m?'err show':'err'; }
async function init(){
  const r=await fetch('/api/info'); const j=await r.json();
  $('modelBadge').textContent=j.model||'speech';
  $('rateBadge').textContent=(j.kind||'codec')+' · '+j.sample_rate+' Hz';
  isQwen=(j.kind==='qwen3_tts');
  $('qwenOpts').style.display=isQwen?'flex':'none';
  if(isQwen){
    const sp=$('speaker'); sp.innerHTML='';
    (j.speakers&&j.speakers.length?j.speakers:['']).forEach(s=>{ const o=document.createElement('option'); o.value=s; o.textContent=s||'(default)'; sp.appendChild(o); });
    if(j.speaker) sp.value=j.speaker;
    const lg=$('lang'); lg.innerHTML='';
    (j.languages&&j.languages.length?j.languages:['english','auto']).forEach(l=>{ const o=document.createElement('option'); o.value=l; o.textContent=l; lg.appendChild(o); });
    if(j.language) lg.value=j.language;
    $('instruct').value=j.instruct||'';
  }
  $('maxTokens').value=j.max_new_tokens;
  $('temp').value=j.temperature;
  $('topK').value=j.top_k;
  $('topP').value=j.top_p;
  $('repPen').value=j.repetition_penalty;
  $('seed').value=j.seed;
}
async function synth(){
  if(busy) return;
  const text=$('text').value.trim(); if(!text) return;
  showErr(''); setBusy(true);
  try{
    const payload={
      text, max_new_tokens:parseInt($('maxTokens').value,10),
      temperature:parseFloat($('temp').value), top_k:parseInt($('topK').value,10),
      top_p:parseFloat($('topP').value), repetition_penalty:parseFloat($('repPen').value),
      seed:parseInt($('seed').value,10)
    };
    if(isQwen){ payload.speaker=$('speaker').value; payload.language=$('lang').value; payload.instruct=$('instruct').value; }
    const r=await fetch('/api/synthesize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
    if(!r.ok){ const j=await r.json().catch(()=>({error:'synthesize failed'})); throw new Error(j.error||'synthesize failed'); }
    const ms=r.headers.get('X-Elapsed-Ms')||'0';
    const blob=await r.blob(); const url=URL.createObjectURL(blob);
    const item=document.createElement('div'); item.className='history-item';
    const meta=document.createElement('div'); meta.className='row';
    meta.innerHTML='<span style="flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap"></span><span class="badge">'+(parseInt(ms,10)/1000).toFixed(2)+'s</span>';
    meta.firstChild.textContent=text;
    const aud=document.createElement('audio'); aud.controls=true; aud.autoplay=true; aud.src=url;
    const dl=document.createElement('a'); dl.href=url; dl.download='speech.wav'; dl.textContent='Download WAV'; dl.style.color='var(--accent)'; dl.style.fontSize='12px';
    item.appendChild(meta); item.appendChild(aud); item.appendChild(dl);
    $('list').prepend(item);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); }
}
$('goBtn').onclick=synth;
init().catch(e=>showErr(e.message));
</script></body></html>)HTML";
  return out;
}

inline std::string unified_page_html() {
  std::string out = R"HTML(<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>llm — Model WebUI</title><style>)HTML";
  out += shared_css();
  out += R"HTML(</style></head><body><div class="app">
<header>
  <div class="brand"><span class="dot" id="dot"></span><span>llm WebUI</span></div>
  <div class="tabs">
    <button class="tab active" data-tab="chat">Chat</button>
    <button class="tab" data-tab="stt">Speech-to-Text</button>
    <button class="tab" data-tab="tts">Text-to-Speech</button>
    <button class="tab" data-tab="voice">Voice Chat</button>
  </div>
  <div class="row" style="flex:0 0 auto">
    <span class="badge" id="slotChat">Chat: none</span>
    <span class="badge" id="slotStt">STT: none</span>
    <span class="badge" id="slotTts">TTS: none</span>
  </div>
</header>
<div class="main">
  <aside>
    <div style="font-weight:700;font-size:13px">Models</div>
    <div class="row">
      <input id="customPath" placeholder="/path/to/model/dir">
      <button id="loadCustomBtn" style="flex:0 0 auto">Load</button>
    </div>
    <div id="modelList" style="display:flex;flex-direction:column;gap:6px"></div>
    <hr style="border:0;border-top:1px solid var(--border);width:100%">
    <div id="chatParams" style="display:flex;flex-direction:column;gap:10px">
      <div style="font-weight:700;font-size:13px">Chat Settings</div>
      <div class="field"><label>Template</label>
        <select id="tpl">
          <option value="dialogue">dialogue</option><option value="plain">plain</option>
          <option value="chatml">chatml</option><option value="qwen">qwen</option>
          <option value="qwen2.5">qwen2.5</option><option value="qwen3">qwen3</option><option value="qwen4">qwen4</option>
        </select>
      </div>
      <div class="row">
        <div class="field" id="thinkWrap"><label>Thinking</label><select id="thinking"><option value="on">on</option><option value="off">off</option></select></div>
        <div class="field" id="effortWrap"><label>Effort</label><select id="effort"><option value="">default</option><option value="xhigh">xhigh</option><option value="high">high</option><option value="low">low</option><option value="off">off</option></select></div>
      </div>
      <div class="row">
        <div class="field"><label>Max Tokens</label><input id="cMax" type="number" min="1" value="128"></div>
        <div class="field"><label>Temp</label><input id="cTemp" type="number" step="0.05" min="0" value="0.8"></div>
      </div>
      <div class="row">
        <div class="field"><label>Top-K</label><input id="cTopK" type="number" min="0" value="40"></div>
        <div class="field"><label>Top-P</label><input id="cTopP" type="number" step="0.05" min="0.01" max="1" value="0.9"></div>
      </div>
      <div class="row">
        <div class="field"><label>Rep Penalty</label><input id="cRep" type="number" step="0.05" min="0.1" value="1.0"></div>
        <div class="field"><label>Seed</label><input id="cSeed" type="number" value="1"></div>
      </div>
    </div>
    <div id="errBox" class="err"></div>
  </aside>

  <div class="content" id="pane-chat">
    <div class="messages" id="chatMsgs"></div>
    <div class="composer">
      <button id="chatReset" class="danger">Reset</button>
      <textarea id="chatIn" rows="2" placeholder="Load a chat model and type a message..."></textarea>
      <button id="chatSend" class="primary">Send</button>
    </div>
  </div>

  <div class="content" id="pane-stt" style="display:none;padding:18px;gap:14px;overflow-y:auto">
    <div class="card">
      <div class="row">
        <div class="field"><label>Language</label><input id="sttLang" value="en"></div>
        <div class="field"><label>Task</label><select id="sttTask"><option value="transcribe">transcribe</option><option value="translate">translate</option></select></div>
        <div class="field"><label>Max Tokens</label><input id="sttMax" type="number" min="0" value="0"></div>
      </div>
      <div class="row">
        <button id="sttRec" class="primary">Record Microphone</button>
        <input id="sttFile" type="file" accept=".wav,audio/wav" style="display:none">
        <button id="sttPick">Upload WAV</button>
      </div>
    </div>
    <div class="card" style="flex:1"><div style="font-weight:600">Transcripts</div><div id="sttList" style="display:flex;flex-direction:column;gap:10px"></div></div>
  </div>

  <div class="content" id="pane-tts" style="display:none;padding:18px;gap:14px;overflow-y:auto">
    <div class="card">
      <div class="row" id="ttsQwenRow" style="display:none">
        <div class="field"><label>Speaker</label><select id="ttsSpeaker"></select></div>
        <div class="field"><label>Language</label><select id="ttsLang"></select></div>
        <div class="field"><label>Instruct</label><input id="ttsInstruct" placeholder="optional"></div>
      </div>
      <textarea id="ttsText" rows="3" placeholder="Enter text to synthesize..."></textarea>
      <div class="row"><button id="ttsGo" class="primary">Synthesize</button></div>
    </div>
    <div class="card" style="flex:1"><div style="font-weight:600">Audio Clips</div><div id="ttsList" style="display:flex;flex-direction:column;gap:10px"></div></div>
  </div>

  <div class="content" id="pane-voice" style="display:none;padding:18px;gap:14px;overflow-y:auto">
    <div class="card">
      <div style="font-weight:600">Voice Chat (Microphone &rarr; Whisper STT &rarr; Chat LLM &rarr; Speech TTS)</div>
      <div class="row">
        <button id="vRec" class="primary">Hold / Click to Talk</button>
        <button id="vReset" class="danger" style="flex:0 0 auto">Reset Chat</button>
      </div>
      <div id="vStatus" style="font-size:12px;color:var(--muted)">Load STT, Chat, and optionally TTS models from the sidebar.</div>
    </div>
    <div class="card" style="flex:1"><div id="vLog" style="display:flex;flex-direction:column;gap:10px"></div></div>
  </div>
</div></div>
<script>)HTML";
  out += wav_recorder_js();
  out += R"HTML(
const $ = id => document.getElementById(id);
let busy = false, state = {};
const sttRecorder = new MicRecorder(), voiceRecorder = new MicRecorder();
function setBusy(v){ busy=v; $('dot').className=v?'dot busy':'dot'; $('chatSend').disabled=v; $('ttsGo').disabled=v; $('loadCustomBtn').disabled=v; }
function showErr(m){ const e=$('errBox'); e.textContent=m||''; e.className=m?'err show':'err'; }
function syncTpl(){ const t=$('tpl').value; $('thinkWrap').style.display=(t==='qwen3'||t==='qwen4')?'flex':'none'; $('effortWrap').style.display=(t==='qwen4')?'flex':'none'; }
$('tpl').onchange=syncTpl;
document.querySelectorAll('.tab').forEach(btn=>btn.onclick=()=>{
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  btn.classList.add('active');
  ['chat','stt','tts','voice'].forEach(k=>$('pane-'+k).style.display=(btn.dataset.tab===k)?'flex':'none');
});
function renderState(j){
  state=j;
  $('slotChat').textContent='Chat: '+(j.chat.loaded?j.chat.name:'none');
  $('slotChat').className=j.chat.loaded?'badge ok':'badge';
  $('slotStt').textContent='STT: '+(j.stt.loaded?j.stt.name:'none');
  $('slotStt').className=j.stt.loaded?'badge ok':'badge';
  $('slotTts').textContent='TTS: '+(j.tts.loaded?j.tts.name:'none');
  $('slotTts').className=j.tts.loaded?'badge ok':'badge';
  if(j.chat.loaded){
    $('tpl').value=j.chat.template||'dialogue';
    $('thinking').value=j.chat.thinking?'on':'off';
    $('effort').value=j.chat.reasoning_effort||'';
    syncTpl();
  }
  const isQ=j.tts.loaded && j.tts.kind==='qwen3_tts';
  $('ttsQwenRow').style.display=isQ?'flex':'none';
  if(isQ){
    const sp=$('ttsSpeaker'); sp.innerHTML='';
    (j.tts.speakers&&j.tts.speakers.length?j.tts.speakers:['']).forEach(s=>{ const o=document.createElement('option'); o.value=s; o.textContent=s||'(default)'; sp.appendChild(o); });
    const lg=$('ttsLang'); lg.innerHTML='';
    (j.tts.languages&&j.tts.languages.length?j.tts.languages:['english','auto']).forEach(l=>{ const o=document.createElement('option'); o.value=l; o.textContent=l; lg.appendChild(o); });
  }
}
async function refreshInfo(){
  const [ir, mr] = await Promise.all([fetch('/api/info'), fetch('/api/models')]);
  renderState(await ir.json());
  const mj = await mr.json();
  const list = $('modelList'); list.innerHTML='';
  (mj.models||[]).forEach(m=>{
    const row=document.createElement('div'); row.className='model-item';
    const left=document.createElement('div'); left.style.minWidth='0';
    left.innerHTML='<div class="name"></div><div class="kind"></div>';
    left.children[0].textContent=m.name; left.children[0].title=m.path;
    left.children[1].textContent=m.kind;
    const btn=document.createElement('button'); btn.textContent='Load'; btn.style.flex='0 0 auto';
    btn.onclick=()=>loadModel(m.path, '');
    row.appendChild(left); row.appendChild(btn); list.appendChild(row);
  });
}
async function loadModel(path, slot){
  if(!path||busy) return; showErr(''); setBusy(true);
  try{
    const r=await fetch('/api/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({path,slot})});
    const j=await r.json();
    if(!r.ok) throw new Error(j.error||'load failed');
    renderState(j);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); }
}
$('loadCustomBtn').onclick=()=>loadModel($('customPath').value.trim(), '');
function addChatMsg(role, text, thought, ms){
  const d=document.createElement('div'); d.className='msg '+role;
  const meta=document.createElement('div'); meta.className='meta';
  meta.innerHTML='<span>'+role+'</span><span>'+(ms!=null?(ms/1000).toFixed(2)+'s':'')+'</span>';
  d.appendChild(meta);
  if(thought){
    const det=document.createElement('details'); det.className='thought';
    det.innerHTML='<summary>Thought</summary><div style="margin-top:6px"></div>';
    det.lastChild.textContent=thought; d.appendChild(det);
  }
  const b=document.createElement('div'); b.textContent=text; d.appendChild(b);
  $('chatMsgs').appendChild(d); $('chatMsgs').scrollTop=$('chatMsgs').scrollHeight;
}
async function sendChat(msg){
  const payload={
    message:msg, template:$('tpl').value, thinking:$('thinking').value==='on', reasoning_effort:$('effort').value,
    max_new_tokens:parseInt($('cMax').value,10), temperature:parseFloat($('cTemp').value),
    top_k:parseInt($('cTopK').value,10), top_p:parseFloat($('cTopP').value),
    repetition_penalty:parseFloat($('cRep').value), seed:parseInt($('cSeed').value,10)
  };
  const r=await fetch('/api/chat',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  const j=await r.json();
  if(!r.ok) throw new Error(j.error||'chat failed');
  return j;
}
$('chatSend').onclick=async()=>{
  if(busy) return; const msg=$('chatIn').value.trim(); if(!msg) return;
  $('chatIn').value=''; showErr(''); addChatMsg('user', msg); setBusy(true);
  try{ const j=await sendChat(msg); addChatMsg('assistant', j.reply, j.thought||'', j.elapsed_ms); }
  catch(e){ showErr(e.message); } finally{ setBusy(false); $('chatIn').focus(); }
};
$('chatIn').addEventListener('keydown', e=>{ if(e.key==='Enter'&&!e.shiftKey){ e.preventDefault(); $('chatSend').click(); }});
async function resetChat(){ await fetch('/api/reset',{method:'POST'}); $('chatMsgs').innerHTML=''; $('vLog').innerHTML=''; }
$('chatReset').onclick=resetChat; $('vReset').onclick=resetChat;

async function runStt(blob){
  const qs=new URLSearchParams({language:$('sttLang').value||'en', task:$('sttTask').value, max_new_tokens:$('sttMax').value||'0'});
  const r=await fetch('/api/transcribe?'+qs.toString(),{method:'POST',headers:{'Content-Type':'audio/wav'},body:blob});
  const j=await r.json();
  if(!r.ok) throw new Error(j.error||'transcribe failed');
  return j;
}
$('sttRec').onclick=async()=>{
  showErr('');
  if(!sttRecorder.active){
    try{ await sttRecorder.start(); $('sttRec').textContent='Stop & Transcribe'; $('sttRec').className='rec'; }
    catch(e){ showErr('Mic: '+e.message); }
  }else{
    $('sttRec').textContent='Record Microphone'; $('sttRec').className='primary'; setBusy(true);
    try{
      const wav=await sttRecorder.stop(); const j=await runStt(wav);
      const it=document.createElement('div'); it.className='history-item';
      it.innerHTML='<div class="row"><span class="badge">mic</span><span class="badge">'+(j.elapsed_ms/1000).toFixed(2)+'s</span></div><div></div>';
      it.lastChild.textContent=j.text||'(empty)'; $('sttList').prepend(it);
    }catch(e){ showErr(e.message); } finally{ setBusy(false); }
  }
};
$('sttPick').onclick=()=>$('sttFile').click();
$('sttFile').onchange=async()=>{
  const f=$('sttFile').files[0]; $('sttFile').value=''; if(!f) return;
  showErr(''); setBusy(true);
  try{
    const j=await runStt(f);
    const it=document.createElement('div'); it.className='history-item';
    it.innerHTML='<div class="row"><span class="badge"></span><span class="badge">'+(j.elapsed_ms/1000).toFixed(2)+'s</span></div><div></div>';
    it.firstChild.firstChild.textContent=f.name; it.lastChild.textContent=j.text||'(empty)';
    $('sttList').prepend(it);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); }
};

async function runTts(text){
  const payload={ text };
  if(state.tts && state.tts.kind==='qwen3_tts'){
    payload.speaker=$('ttsSpeaker').value; payload.language=$('ttsLang').value; payload.instruct=$('ttsInstruct').value;
  }
  const r=await fetch('/api/synthesize',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
  if(!r.ok){ const j=await r.json().catch(()=>({error:'tts failed'})); throw new Error(j.error||'tts failed'); }
  return { blob: await r.blob(), ms: parseInt(r.headers.get('X-Elapsed-Ms')||'0',10) };
}
$('ttsGo').onclick=async()=>{
  if(busy) return; const text=$('ttsText').value.trim(); if(!text) return;
  showErr(''); setBusy(true);
  try{
    const {blob,ms}=await runTts(text); const url=URL.createObjectURL(blob);
    const it=document.createElement('div'); it.className='history-item';
    it.innerHTML='<div class="row"><span style="flex:1"></span><span class="badge">'+(ms/1000).toFixed(2)+'s</span></div>';
    it.firstChild.firstChild.textContent=text;
    const aud=document.createElement('audio'); aud.controls=true; aud.autoplay=true; aud.src=url;
    it.appendChild(aud); $('ttsList').prepend(it);
  }catch(e){ showErr(e.message); } finally{ setBusy(false); }
};

$('vRec').onclick=async()=>{
  showErr('');
  if(!voiceRecorder.active){
    try{ await voiceRecorder.start(); $('vRec').textContent='Stop & Send'; $('vRec').className='rec'; $('vStatus').textContent='Recording...'; }
    catch(e){ showErr('Mic: '+e.message); }
  }else{
    $('vRec').textContent='Hold / Click to Talk'; $('vRec').className='primary'; setBusy(true);
    try{
      $('vStatus').textContent='Transcribing...';
      const wav=await voiceRecorder.stop();
      const stt=await runStt(wav);
      const userText=(stt.text||'').trim();
      if(!userText){ $('vStatus').textContent='Heard empty transcript.'; return; }
      const item=document.createElement('div'); item.className='history-item';
      const u=document.createElement('div'); u.innerHTML='<strong>You:</strong> '; u.appendChild(document.createTextNode(userText));
      item.appendChild(u); $('vLog').prepend(item);
      if(state.chat && state.chat.loaded){
        $('vStatus').textContent='Generating reply...';
        const chat=await sendChat(userText);
        const a=document.createElement('div'); a.innerHTML='<strong>Model:</strong> '; a.appendChild(document.createTextNode(chat.reply));
        item.appendChild(a);
        if(state.tts && state.tts.loaded && chat.reply){
          $('vStatus').textContent='Synthesizing speech...';
          const tts=await runTts(chat.reply);
          const aud=document.createElement('audio'); aud.controls=true; aud.autoplay=true; aud.src=URL.createObjectURL(tts.blob);
          item.appendChild(aud);
        }
      }
      $('vStatus').textContent='Ready.';
    }catch(e){ showErr(e.message); $('vStatus').textContent='Error.'; } finally{ setBusy(false); }
  }
};
refreshInfo().catch(e=>showErr(e.message));
</script></body></html>)HTML";
  return out;
}

}  // namespace webui
