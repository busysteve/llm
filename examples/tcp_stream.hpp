#pragma once

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace tcp_stream {

struct Endpoint {
  std::string host;
  std::string port;
};

struct OwnedFd {
  int fd = -1;
  OwnedFd() = default;
  explicit OwnedFd(int raw) : fd(raw) {}
  OwnedFd(const OwnedFd&) = delete;
  OwnedFd& operator=(const OwnedFd&) = delete;
  OwnedFd(OwnedFd&& other) noexcept : fd(other.fd) { other.fd = -1; }
  OwnedFd& operator=(OwnedFd&& other) noexcept {
    if (this != &other) {
      reset();
      fd = other.fd;
      other.fd = -1;
    }
    return *this;
  }
  ~OwnedFd() { reset(); }
  void reset() {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
  int get() const { return fd; }
};

struct StreamEnds {
  int in_fd = STDIN_FILENO;
  int out_fd = STDOUT_FILENO;
  OwnedFd in_owned;
  OwnedFd out_owned;
};

struct Addrinfo {
  addrinfo* list = nullptr;
  ~Addrinfo() {
    if (list != nullptr) ::freeaddrinfo(list);
  }
  Addrinfo() = default;
  Addrinfo(const Addrinfo&) = delete;
  Addrinfo& operator=(const Addrinfo&) = delete;
};

inline void ignore_sigpipe() {
  std::signal(SIGPIPE, SIG_IGN);
}

inline void check_port(const std::string& port, const char* reason) {
  if (port.empty() || port.size() > 5) throw std::runtime_error(reason);
  unsigned long value = 0;
  for (char ch : port) {
    if (ch < '0' || ch > '9') throw std::runtime_error(reason);
    value = value * 10ul + static_cast<unsigned long>(ch - '0');
  }
  if (value > 65535ul) throw std::runtime_error(reason);
}

inline Endpoint make_endpoint(std::string host, std::string port, const char* reason) {
  if (host.empty()) throw std::runtime_error(reason);
  check_port(port, reason);
  return Endpoint{std::move(host), std::move(port)};
}

inline void set_reuse(int fd) {
  const int on = 1;
  ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
}

inline void set_stream_opts(int fd) {
  const int on = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
  ::setsockopt(fd, SOL_SOCKET, SO_KEEPALIVE, &on, sizeof(on));
}

inline OwnedFd listen_tcp(const std::string& host, const std::string& port, int backlog = 4) {
  check_port(port, "listen");
  if (host.empty()) throw std::runtime_error("listen");
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_ADDRCONFIG | AI_PASSIVE;
  Addrinfo info;
  if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &info.list) != 0) throw std::runtime_error("listen");
  for (addrinfo* it = info.list; it != nullptr; it = it->ai_next) {
    const int raw = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
    if (raw < 0) continue;
    OwnedFd owned(raw);
    set_reuse(owned.get());
    if (::bind(owned.get(), it->ai_addr, it->ai_addrlen) != 0) continue;
    if (::listen(owned.get(), backlog) != 0) continue;
    return owned;
  }
  throw std::runtime_error("listen");
}

inline OwnedFd connect_tcp(const std::string& host, const std::string& port) {
  check_port(port, "connect");
  if (host.empty()) throw std::runtime_error("connect");
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_protocol = IPPROTO_TCP;
  hints.ai_flags = AI_ADDRCONFIG;
  Addrinfo info;
  if (::getaddrinfo(host.c_str(), port.c_str(), &hints, &info.list) != 0) throw std::runtime_error("connect");
  for (addrinfo* it = info.list; it != nullptr; it = it->ai_next) {
    const int raw = ::socket(it->ai_family, it->ai_socktype, it->ai_protocol);
    if (raw < 0) continue;
    OwnedFd owned(raw);
    if (::connect(owned.get(), it->ai_addr, it->ai_addrlen) != 0) continue;
    set_stream_opts(owned.get());
    return owned;
  }
  throw std::runtime_error("connect");
}

inline OwnedFd connect_tcp_retry(const Endpoint& end, int retry_ms = 200) {
  bool logged = false;
  for (;;) {
    try {
      OwnedFd conn = connect_tcp(end.host, end.port);
      if (logged) {
        std::fprintf(stderr, "tcp: connected to %s:%s\n", end.host.c_str(), end.port.c_str());
      }
      return conn;
    } catch (const std::exception&) {
      if (!logged) {
        std::fprintf(stderr, "tcp: waiting for %s:%s...\n", end.host.c_str(), end.port.c_str());
        logged = true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(retry_ms));
    }
  }
}

inline OwnedFd accept_one(int listen_fd) {
  int raw = -1;
  do {
    raw = ::accept(listen_fd, nullptr, nullptr);
  } while (raw < 0 && errno == EINTR);
  if (raw < 0) throw std::runtime_error("listen");
  OwnedFd owned(raw);
  set_stream_opts(owned.get());
  return owned;
}

inline uint16_t bound_port(int fd) {
  sockaddr_storage storage{};
  socklen_t length = sizeof(storage);
  if (::getsockname(fd, reinterpret_cast<sockaddr*>(&storage), &length) != 0) throw std::runtime_error("listen");
  if (storage.ss_family == AF_INET) return ntohs(reinterpret_cast<sockaddr_in*>(&storage)->sin_port);
  if (storage.ss_family == AF_INET6) return ntohs(reinterpret_cast<sockaddr_in6*>(&storage)->sin6_port);
  throw std::runtime_error("listen");
}

inline bool is_peer_closed(int fd) {
  if (fd < 0) return true;
  pollfd pfd{};
  pfd.fd = fd;
  pfd.events = POLLIN | POLLERR | POLLHUP;
  const int rc = ::poll(&pfd, 1, 0);
  if (rc <= 0) return false;
  if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return true;
  if (pfd.revents & POLLIN) {
    char ch = 0;
    const ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
    if (n == 0) return true;
    if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
  }
  return false;
}

// Listen first, then connect downstream, then accept. One connection stays open.
inline StreamEnds open_ends(const std::optional<Endpoint>& from, const std::optional<Endpoint>& to) {
  StreamEnds ends;
  OwnedFd listener;
  if (from) listener = listen_tcp(from->host, from->port);
  if (to) {
    ends.out_owned = connect_tcp(to->host, to->port);
    ends.out_fd = ends.out_owned.get();
  }
  if (from) {
    ends.in_owned = accept_one(listener.get());
    ends.in_fd = ends.in_owned.get();
  }
  return ends;
}

inline void write_full(int fd, const unsigned char* data, size_t n) {
  while (n > 0) {
    ssize_t wrote;
    do {
      wrote = ::write(fd, data, n);
    } while (wrote < 0 && errno == EINTR);
    if (wrote <= 0) throw std::runtime_error("io");
    data += wrote;
    n -= static_cast<size_t>(wrote);
  }
}

inline void write_text(int fd, std::string_view text) {
  if (!text.empty()) {
    write_full(fd, reinterpret_cast<const unsigned char*>(text.data()), text.size());
  }
}

inline void write_line(int fd, std::string_view text) {
  std::string out;
  out.reserve(text.size() + 1u);
  out.append(text.data(), text.size());
  out.push_back('\n');
  write_full(fd, reinterpret_cast<const unsigned char*>(out.data()), out.size());
}

// Persistent output writer: writes to STDOUT_FILENO when `to` is unset, or to a
// TCP connection when `to` is set. With `keep_open`, waits for `to` on startup
// and automatically reconnects if the downstream peer closes or drops.
class OutputWriter {
 public:
  OutputWriter(std::optional<Endpoint> to, bool keep_open, int retry_ms = 200)
      : to_(std::move(to)), keep_open_(keep_open), retry_ms_(retry_ms) {}

  void connect_initial() {
    if (!to_) {
      fd_ = STDOUT_FILENO;
      return;
    }
    if (keep_open_) {
      conn_ = connect_tcp_retry(*to_, retry_ms_);
    } else {
      conn_ = connect_tcp(to_->host, to_->port);
    }
    fd_ = conn_.get();
  }

  bool is_tcp() const { return to_.has_value(); }

  void write_full(const unsigned char* data, size_t n) {
    if (n == 0) return;
    if (!to_) {
      tcp_stream::write_full(fd_, data, n);
      return;
    }
    for (;;) {
      if (keep_open_ && (fd_ < 0 || is_peer_closed(fd_))) {
        reconnect();
      }
      const unsigned char* ptr = data;
      size_t rem = n;
      bool failed = false;
      while (rem > 0) {
        ssize_t wrote;
        do {
          wrote = ::write(fd_, ptr, rem);
        } while (wrote < 0 && errno == EINTR);
        if (wrote <= 0) {
          failed = true;
          break;
        }
        ptr += wrote;
        rem -= static_cast<size_t>(wrote);
      }
      if (!failed) return;
      if (!keep_open_) throw std::runtime_error("io");
      conn_.reset();
      fd_ = -1;
      reconnect();
    }
  }

  void write_line(std::string_view text) {
    std::string out;
    out.reserve(text.size() + 1u);
    out.append(text.data(), text.size());
    out.push_back('\n');
    write_full(reinterpret_cast<const unsigned char*>(out.data()), out.size());
  }

 private:
  void reconnect() {
    conn_.reset();
    fd_ = -1;
    conn_ = connect_tcp_retry(*to_, retry_ms_);
    fd_ = conn_.get();
  }

  std::optional<Endpoint> to_;
  bool keep_open_ = false;
  int retry_ms_ = 200;
  OwnedFd conn_;
  int fd_ = STDOUT_FILENO;
};

inline std::vector<unsigned char> read_all(int fd) {
  std::vector<unsigned char> out;
  unsigned char buf[16384];
  for (;;) {
    ssize_t n;
    do {
      n = ::read(fd, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::runtime_error("io");
    if (n == 0) break;
    out.insert(out.end(), buf, buf + n);
  }
  return out;
}

template <class Fn>
inline void for_each_line(int fd, Fn fn) {
  std::string line;
  unsigned char buf[4096];
  auto emit = [&](std::string& text) {
    if (!text.empty() && text.back() == '\r') text.pop_back();
    const bool keep = fn(text);
    text.clear();
    return keep;
  };
  for (;;) {
    ssize_t n;
    do {
      n = ::read(fd, buf, sizeof(buf));
    } while (n < 0 && errno == EINTR);
    if (n < 0) throw std::runtime_error("io");
    if (n == 0) break;
    for (ssize_t i = 0; i < n; ++i) {
      if (buf[static_cast<size_t>(i)] == '\n') {
        if (!emit(line)) return;
      } else {
        line.push_back(static_cast<char>(buf[static_cast<size_t>(i)]));
      }
    }
  }
  if (!line.empty()) emit(line);
}

inline void self_test_loopback() {
  // 1. Basic loopback and sequential client reconnections on one persistent listener.
  OwnedFd listener = listen_tcp("127.0.0.1", "0");
  const std::string port = std::to_string(bound_port(listener.get()));
  std::exception_ptr client_err;
  std::thread sender([&] {
    try {
      {
        OwnedFd conn1 = connect_tcp("127.0.0.1", port);
        write_line(conn1.get(), "alpha");
        write_text(conn1.get(), "beta\r\ngamma");
      }
      {
        OwnedFd conn2 = connect_tcp("127.0.0.1", port);
        write_line(conn2.get(), "delta");
      }
    } catch (...) {
      client_err = std::current_exception();
    }
  });
  std::vector<std::string> lines;
  for (int session = 0; session < 2; ++session) {
    OwnedFd server = accept_one(listener.get());
    for_each_line(server.get(), [&](const std::string& line) {
      lines.push_back(line);
      return true;
    });
  }
  sender.join();
  if (client_err) std::rethrow_exception(client_err);
  if (lines != std::vector<std::string>{"alpha", "beta", "gamma", "delta"}) {
    throw std::runtime_error("self-test");
  }

  // 2. OutputWriter --keep-open: reconnects after downstream closes and restarts.
  OwnedFd down_listener = listen_tcp("127.0.0.1", "0");
  const std::string down_port = std::to_string(bound_port(down_listener.get()));
  std::vector<std::string> down_lines;
  std::exception_ptr down_err;
  std::thread downstream([&] {
    try {
      // First connection: receive one line, then close to simulate downstream restart.
      {
        OwnedFd c1 = accept_one(down_listener.get());
        for_each_line(c1.get(), [&](const std::string& line) {
          down_lines.push_back(line);
          return false;  // close right after first line
        });
      }
      // Second connection: receive the reconnected line until EOF.
      {
        OwnedFd c2 = accept_one(down_listener.get());
        for_each_line(c2.get(), [&](const std::string& line) {
          down_lines.push_back(line);
          return true;
        });
      }
    } catch (...) {
      down_err = std::current_exception();
    }
  });
  {
    OutputWriter writer(Endpoint{"127.0.0.1", down_port}, /*keep_open=*/true, /*retry_ms=*/20);
    writer.connect_initial();
    writer.write_line("first");
    // Wait briefly so downstream closes c1 cleanly before we send "second".
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    writer.write_line("second");
  }
  downstream.join();
  if (down_err) std::rethrow_exception(down_err);
  if (down_lines != std::vector<std::string>{"first", "second"}) {
    throw std::runtime_error("self-test");
  }
}

}  // namespace tcp_stream
