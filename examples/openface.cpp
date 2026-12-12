#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#ifndef OPENFACE_FIXTURE_DIR
#define OPENFACE_FIXTURE_DIR "tests/fixtures"
#endif

#include "json.hpp"

#include <openssl/evp.h>

#include <curl/curl.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

using llm_example::Json;
using llm_example::parse_json;

constexpr int kMaxAttestations = 32;
constexpr uint64_t kMaxManifest = 32ull << 20;

// Official Ed25519 witness public keys for openface.co and its mirrors.
// A manifest from those hosts must carry a valid signature from one of these keys.
constexpr const char* kPinnedWitnesses[] = {
    "1040fc46439a75614f4efeda20008ee3774a859080b1646e64fa0580fd636e71",  // openface-epyc-datasets
    "61c4c7ba48d414f6a3b191271d2e08e8ab2bfb9a7b22bc3e12c047838c0c0837",  // openface-witness-1
};

constexpr const char* kPinnedWitnessNames[] = {
    "openface-epyc-datasets",
    "openface-witness-1",
};

// The eight small-order points, plus the two non-canonical sign-bit encodings of (0, 1) and (0, p-1).
constexpr const char* kSmallOrder[] = {
    "0100000000000000000000000000000000000000000000000000000000000000",
    "0100000000000000000000000000000000000000000000000000000000000080",
    "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff7f",
    "ecffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    "0000000000000000000000000000000000000000000000000000000000000000",
    "0000000000000000000000000000000000000000000000000000000000000080",
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac037a",
    "c7176a703d4dd84fba3c0b760d10670f2a2053fa2c39ccc64ec7fd7792ac03fa",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc05",
    "26e8958fc2b227b045c3f489f2ef98f0d5dfac05d3c63339b13802886d53fc85",
};

constexpr const char* kMirrors[] = {
    "https://openface.co",
    "https://us.mirror.openface.co",
    "https://nl.mirror.openface.co",
    "https://se.mirror.openface.co",
};

struct FileEntry {
  std::string path;
  int64_t size_bytes = 0;
  std::string sha256;
  std::string pieces_root;
  std::string format;
};

struct Security {
  std::string status;
  bool has_pickle = false;
  std::vector<std::string> pickle_files;
  bool has_python = false;
  std::vector<std::string> python_files;
  std::string notes;
};

struct Attestation {
  std::string witness_id;
  std::string public_key_hex;
  std::string signature_hex;
  std::string signature_v2_hex;
  std::string signed_at;
};

struct Manifest {
  std::string schema_version;
  std::string repo_id;
  std::string repo_type;
  std::string revision;
  std::string subset;
  std::vector<std::string> include_prefixes;
  int part_index = 0;
  int part_total = 0;
  std::string upstream_url;
  std::string license;
  std::vector<std::string> tags;
  int64_t total_size_bytes = 0;
  int64_t piece_length = 0;
  std::string infohash_v1;
  std::string infohash_v2;
  std::string magnet_uri;
  std::vector<std::string> webseeds;
  std::vector<std::string> trackers;
  std::vector<FileEntry> files;
  Security security;
  std::vector<Attestation> attestations;
  std::string created_at;
};

struct WitnessKeys {
  std::vector<std::array<uint8_t, 32>> keys;
};

void append_json_u(std::string& out, uint32_t cp) {
  char buf[8];
  std::snprintf(buf, sizeof(buf), "\\u%04x", cp);
  out += buf;
}

// encoding/json HTML-escapes '&', '<', '>', U+2028, and U+2029. The witness signs that form.
void append_json_string(std::string& out, const std::string& text) {
  out.push_back('"');
  for (size_t i = 0; i < text.size();) {
    const auto c = static_cast<unsigned char>(text[i]);
    if (c < 0x80) {
      if (c == '"' || c == '\\') {
        out.push_back('\\');
        out.push_back(static_cast<char>(c));
      } else if (c == '\b') {
        out += "\\b";
      } else if (c == '\f') {
        out += "\\f";
      } else if (c == '\n') {
        out += "\\n";
      } else if (c == '\r') {
        out += "\\r";
      } else if (c == '\t') {
        out += "\\t";
      } else if (c < 0x20 || c == '&' || c == '<' || c == '>') {
        append_json_u(out, c);
      } else {
        out.push_back(static_cast<char>(c));
      }
      ++i;
      continue;
    }
    uint32_t cp = 0;
    int need = 0;
    if ((c & 0xe0) == 0xc0) {
      cp = c & 0x1f;
      need = 2;
    } else if ((c & 0xf0) == 0xe0) {
      cp = c & 0x0f;
      need = 3;
    } else if ((c & 0xf8) == 0xf0) {
      cp = c & 0x07;
      need = 4;
    }
    if (need == 0 || i + static_cast<size_t>(need) > text.size()) {
      append_json_u(out, 0xfffd);
      ++i;
      continue;
    }
    bool ok = cp >= (need == 2 ? 0x80u : need == 3 ? 0x800u : 0x10000u);
    for (int k = 1; k < need; ++k) {
      const auto cont = static_cast<unsigned char>(text[i + static_cast<size_t>(k)]);
      if ((cont & 0xc0) != 0x80) ok = false;
      cp = (cp << 6) | (cont & 0x3f);
    }
    if (!ok || cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff)) {
      append_json_u(out, 0xfffd);
      ++i;
      continue;
    }
    if (cp == 0x2028 || cp == 0x2029) append_json_u(out, cp);
    else out.append(text, i, static_cast<size_t>(need));
    i += static_cast<size_t>(need);
  }
  out.push_back('"');
}

std::string json_string(const std::string& text) {
  std::string out;
  append_json_string(out, text);
  return out;
}

class JsonObject {
 public:
  void raw(const char* key, const std::string& value) {
    if (!first_) out_.push_back(',');
    first_ = false;
    out_.push_back('"');
    out_ += key;
    out_ += "\":";
    out_ += value;
  }
  void str(const char* key, const std::string& value) { raw(key, json_string(value)); }
  void i64(const char* key, int64_t value) { raw(key, std::to_string(value)); }
  void boolean(const char* key, bool value) { raw(key, value ? "true" : "false"); }
  void strs(const char* key, const std::vector<std::string>& values) {
    std::string array = "[";
    for (size_t i = 0; i < values.size(); ++i) {
      if (i) array.push_back(',');
      append_json_string(array, values[i]);
    }
    array.push_back(']');
    raw(key, array);
  }
  std::string finish() const { return "{" + out_ + "}"; }

 private:
  std::string out_;
  bool first_ = true;
};

int hex_value(char c) {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return c - 'a' + 10;
  if (c >= 'A' && c <= 'F') return c - 'A' + 10;
  return -1;
}

bool hex_decode(const std::string& text, std::vector<uint8_t>& out) {
  if (text.size() % 2 != 0) return false;
  out.resize(text.size() / 2);
  for (size_t i = 0; i < out.size(); ++i) {
    const int hi = hex_value(text[i * 2]);
    const int lo = hex_value(text[i * 2 + 1]);
    if (hi < 0 || lo < 0) return false;
    out[i] = static_cast<uint8_t>((hi << 4) | lo);
  }
  return true;
}

bool hex_decode_n(const std::string& text, uint8_t* out, size_t n) {
  std::vector<uint8_t> bytes;
  if (!hex_decode(text, bytes) || bytes.size() != n) return false;
  std::memcpy(out, bytes.data(), n);
  return true;
}

std::string hex_encode(const uint8_t* data, size_t n) {
  static const char* kHex = "0123456789abcdef";
  std::string out(n * 2, '0');
  for (size_t i = 0; i < n; ++i) {
    out[i * 2] = kHex[data[i] >> 4];
    out[i * 2 + 1] = kHex[data[i] & 0xf];
  }
  return out;
}

std::string lower_ascii(std::string text) {
  for (char& c : text) {
    if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
  }
  return text;
}

std::string trim(const std::string& text) {
  size_t begin = 0;
  while (begin < text.size() && std::isspace(static_cast<unsigned char>(text[begin]))) ++begin;
  size_t end = text.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(text[end - 1]))) --end;
  return text.substr(begin, end - begin);
}

bool is_hex(const std::string& text, size_t n) {
  if (text.size() != n) return false;
  for (char c : text) {
    if (hex_value(c) < 0) return false;
  }
  return true;
}

bool canonical_y(const uint8_t* point) {
  if ((point[31] & 0x7f) != 0x7f) return true;
  for (int i = 1; i <= 30; ++i) {
    if (point[i] != 0xff) return true;
  }
  return point[0] < 0xed;
}

bool is_small_order(const uint8_t* point) {
  const std::string hex = hex_encode(point, 32);
  for (const char* item : kSmallOrder) {
    if (hex == item) return true;
  }
  return false;
}

bool valid_ed25519_point(const uint8_t* point) {
  return canonical_y(point) && !is_small_order(point);
}

std::array<uint8_t, 32> sha256_bytes(const void* data, size_t n) {
  std::array<uint8_t, 32> out{};
  unsigned len = 32;
  if (EVP_Digest(data, n, out.data(), &len, EVP_sha256(), nullptr) != 1 || len != 32) {
    throw std::runtime_error("hash");
  }
  return out;
}

std::string sha256_file(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY | O_NOFOLLOW);
  if (fd < 0) throw std::runtime_error("read");
  struct stat st {};
  if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
    ::close(fd);
    throw std::runtime_error("read");
  }
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  if (!ctx || EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) != 1) {
    EVP_MD_CTX_free(ctx);
    ::close(fd);
    throw std::runtime_error("hash");
  }
  char buf[1 << 16];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      EVP_MD_CTX_free(ctx);
      ::close(fd);
      throw std::runtime_error("read");
    }
    if (n == 0) break;
    if (EVP_DigestUpdate(ctx, buf, static_cast<size_t>(n)) != 1) {
      EVP_MD_CTX_free(ctx);
      ::close(fd);
      throw std::runtime_error("hash");
    }
  }
  ::close(fd);
  std::array<uint8_t, 32> out{};
  unsigned len = 32;
  const int ok = EVP_DigestFinal_ex(ctx, out.data(), &len);
  EVP_MD_CTX_free(ctx);
  if (ok != 1 || len != 32) throw std::runtime_error("hash");
  return hex_encode(out.data(), out.size());
}

bool ed25519_verify(const uint8_t* pub, const uint8_t* sig, const uint8_t* msg, size_t n) {
  EVP_PKEY* key = EVP_PKEY_new_raw_public_key(EVP_PKEY_ED25519, nullptr, pub, 32);
  if (!key) return false;
  EVP_MD_CTX* ctx = EVP_MD_CTX_new();
  if (!ctx) {
    EVP_PKEY_free(key);
    return false;
  }
  int rc = 0;
  if (EVP_DigestVerifyInit(ctx, nullptr, nullptr, nullptr, key) == 1) {
    rc = EVP_DigestVerify(ctx, sig, 64, msg, n);
  }
  EVP_MD_CTX_free(ctx);
  EVP_PKEY_free(key);
  return rc == 1;
}

// Go's time.Time JSON form, truncated to a UTC second. Fractional digits are dropped.
std::string normalize_time(const std::string& text) {
  int year = 0, month = 0, day = 0, hour = 0, minute = 0, second = 0;
  if (std::sscanf(text.c_str(), "%d-%d-%dT%d:%d:%d", &year, &month, &day, &hour, &minute, &second) != 6 ||
      year < 1970 || year > 9999 || month < 1 || month > 12 || day < 1 || day > 31 || hour < 0 || hour > 23 ||
      minute < 0 || minute > 59 || second < 0 || second > 60) {
    throw std::runtime_error("manifest");
  }
  const char* t = std::strchr(text.c_str(), 'T');
  if (!t) throw std::runtime_error("manifest");
  const char* cursor = t + 1;
  int colons = 0;
  while (*cursor && colons < 2) {
    if (*cursor == ':') ++colons;
    ++cursor;
  }
  if (colons != 2 || !std::isdigit(static_cast<unsigned char>(cursor[0])) ||
      !std::isdigit(static_cast<unsigned char>(cursor[1]))) {
    throw std::runtime_error("manifest");
  }
  cursor += 2;
  if (*cursor == '.') {
    ++cursor;
    if (!std::isdigit(static_cast<unsigned char>(*cursor))) throw std::runtime_error("manifest");
    while (std::isdigit(static_cast<unsigned char>(*cursor))) ++cursor;
  }
  int offset = 0;
  if (*cursor == 'Z' && cursor[1] == '\0') {
    offset = 0;
  } else if ((*cursor == '+' || *cursor == '-') && std::isdigit(static_cast<unsigned char>(cursor[1])) &&
             std::isdigit(static_cast<unsigned char>(cursor[2])) && cursor[3] == ':' &&
             std::isdigit(static_cast<unsigned char>(cursor[4])) &&
             std::isdigit(static_cast<unsigned char>(cursor[5])) && cursor[6] == '\0') {
    const int sign = *cursor == '+' ? 1 : -1;
    const int oh = (cursor[1] - '0') * 10 + (cursor[2] - '0');
    const int om = (cursor[4] - '0') * 10 + (cursor[5] - '0');
    if (oh > 23 || om > 59) throw std::runtime_error("manifest");
    offset = sign * (oh * 3600 + om * 60);
  } else {
    throw std::runtime_error("manifest");
  }
  std::tm tm{};
  tm.tm_year = year - 1900;
  tm.tm_mon = month - 1;
  tm.tm_mday = day;
  tm.tm_hour = hour;
  tm.tm_min = minute;
  tm.tm_sec = second;
  const time_t local = timegm(&tm);
  if (local == static_cast<time_t>(-1) && second != 0) throw std::runtime_error("manifest");
  const time_t utc = local - offset;
  std::tm out{};
  if (!gmtime_r(&utc, &out)) throw std::runtime_error("manifest");
  char buf[64];
  std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ", out.tm_year + 1900, out.tm_mon + 1,
                out.tm_mday, out.tm_hour, out.tm_min, out.tm_sec);
  return buf;
}

const Json& need(const Json& obj, const char* key) {
  const Json* found = obj.find(key);
  if (!found) throw std::runtime_error("manifest");
  return *found;
}

std::string need_string(const Json& obj, const char* key) {
  const Json& value = need(obj, key);
  if (value.kind != Json::Kind::String) throw std::runtime_error("manifest");
  return value.s;
}

std::string opt_string(const Json& obj, const char* key) {
  const Json* value = obj.find(key);
  if (!value || value->kind == Json::Kind::Null) return {};
  if (value->kind != Json::Kind::String) throw std::runtime_error("manifest");
  return value->s;
}

int64_t need_i64(const Json& obj, const char* key) {
  const Json& value = need(obj, key);
  if (value.kind != Json::Kind::Number || !std::isfinite(value.n) || std::floor(value.n) != value.n) {
    throw std::runtime_error("manifest");
  }
  if (value.n < static_cast<double>(INT64_MIN) || value.n > static_cast<double>(INT64_MAX)) {
    throw std::runtime_error("manifest");
  }
  return static_cast<int64_t>(value.n);
}

int opt_i64(const Json& obj, const char* key) {
  const Json* value = obj.find(key);
  if (!value || value->kind == Json::Kind::Null) return 0;
  if (value->kind != Json::Kind::Number || !std::isfinite(value->n) || std::floor(value->n) != value->n) {
    throw std::runtime_error("manifest");
  }
  if (value->n < 0 || value->n > 2147483647.0) throw std::runtime_error("manifest");
  return static_cast<int>(value->n);
}

bool opt_bool(const Json& obj, const char* key) {
  const Json* value = obj.find(key);
  if (!value || value->kind == Json::Kind::Null) return false;
  if (value->kind != Json::Kind::Bool) throw std::runtime_error("manifest");
  return value->b;
}

std::vector<std::string> opt_strings(const Json& obj, const char* key) {
  const Json* value = obj.find(key);
  if (!value || value->kind == Json::Kind::Null) return {};
  if (value->kind != Json::Kind::Array) throw std::runtime_error("manifest");
  std::vector<std::string> out;
  out.reserve(value->a.size());
  for (const Json& item : value->a) {
    if (item.kind != Json::Kind::String) throw std::runtime_error("manifest");
    out.push_back(item.s);
  }
  return out;
}

std::string security_json(const Security& security) {
  JsonObject obj;
  obj.str("status", security.status);
  obj.boolean("has_pickle_files", security.has_pickle);
  if (!security.pickle_files.empty()) obj.strs("pickle_files", security.pickle_files);
  if (security.has_python) obj.boolean("has_python_code", true);
  if (!security.python_files.empty()) obj.strs("python_files", security.python_files);
  if (!security.notes.empty()) obj.str("notes", security.notes);
  return obj.finish();
}

std::string file_json(const FileEntry& file) {
  JsonObject obj;
  obj.str("path", file.path);
  obj.i64("size_bytes", file.size_bytes);
  obj.str("sha256", file.sha256);
  if (!file.pieces_root.empty()) obj.str("pieces_root", file.pieces_root);
  if (!file.format.empty()) obj.str("format", file.format);
  return obj.finish();
}

// Go encoding/json field order, with tier forced to 0 and attestations left out.
// That is the byte string CanonicalDigest hashes.
std::string canonical_json(const Manifest& manifest) {
  JsonObject obj;
  obj.str("schema_version", manifest.schema_version);
  obj.str("repo_id", manifest.repo_id);
  obj.str("repo_type", manifest.repo_type);
  obj.str("revision", manifest.revision);
  if (!manifest.subset.empty()) obj.str("subset", manifest.subset);
  if (!manifest.include_prefixes.empty()) obj.strs("include_prefixes", manifest.include_prefixes);
  if (manifest.part_index != 0) obj.i64("part_index", manifest.part_index);
  if (manifest.part_total != 0) obj.i64("part_total", manifest.part_total);
  if (!manifest.upstream_url.empty()) obj.str("upstream_url", manifest.upstream_url);
  if (!manifest.license.empty()) obj.str("license", manifest.license);
  obj.i64("tier", 0);
  if (!manifest.tags.empty()) obj.strs("tags", manifest.tags);
  obj.i64("total_size_bytes", manifest.total_size_bytes);
  obj.i64("piece_length", manifest.piece_length);
  obj.str("infohash_v1", manifest.infohash_v1);
  obj.str("infohash_v2", manifest.infohash_v2);
  obj.str("magnet_uri", manifest.magnet_uri);
  if (!manifest.webseeds.empty()) obj.strs("webseeds", manifest.webseeds);
  if (!manifest.trackers.empty()) obj.strs("trackers", manifest.trackers);
  std::string files = "[";
  for (size_t i = 0; i < manifest.files.size(); ++i) {
    if (i) files.push_back(',');
    files += file_json(manifest.files[i]);
  }
  files.push_back(']');
  obj.raw("files", files);
  obj.raw("security", security_json(manifest.security));
  obj.str("created_at", manifest.created_at);
  return obj.finish();
}

std::array<uint8_t, 32> canonical_digest(const Manifest& manifest) {
  const std::string json = canonical_json(manifest);
  return sha256_bytes(json.data(), json.size());
}

std::string v2_message(const Attestation& att, const std::array<uint8_t, 32>& digest) {
  if (att.witness_id.find('\n') != std::string::npos || att.witness_id.find('\r') != std::string::npos ||
      att.witness_id.find('\0') != std::string::npos) {
    throw std::runtime_error("witness");
  }
  return "openface-witness-v2\n" + att.witness_id + "\n" + att.signed_at + "\n" +
         hex_encode(digest.data(), digest.size());
}

bool verify_attestation(const Attestation& att, const std::array<uint8_t, 32>& digest) {
  uint8_t pub[32];
  uint8_t sig[64];
  if (!hex_decode_n(trim(att.public_key_hex), pub, 32) || !valid_ed25519_point(pub)) return false;
  if (!hex_decode_n(trim(att.signature_hex), sig, 64) || !valid_ed25519_point(sig)) return false;
  if (!ed25519_verify(pub, sig, digest.data(), digest.size())) return false;
  const std::string v2 = trim(att.signature_v2_hex);
  if (v2.empty()) return true;
  uint8_t sig2[64];
  if (!hex_decode_n(v2, sig2, 64) || !valid_ed25519_point(sig2)) return false;
  try {
    const std::string msg = v2_message(att, digest);
    return ed25519_verify(pub, sig2, reinterpret_cast<const uint8_t*>(msg.data()), msg.size());
  } catch (const std::runtime_error&) {
    return false;
  }
}

bool has_invalid_attestation(const Manifest& manifest, const std::array<uint8_t, 32>& digest) {
  if (manifest.attestations.size() > static_cast<size_t>(kMaxAttestations)) return true;
  for (const Attestation& att : manifest.attestations) {
    if (!verify_attestation(att, digest)) return true;
  }
  return false;
}

std::string pinned_name(const uint8_t* pub) {
  const std::string hex = hex_encode(pub, 32);
  for (size_t i = 0; i < sizeof(kPinnedWitnesses) / sizeof(kPinnedWitnesses[0]); ++i) {
    if (hex == kPinnedWitnesses[i]) return kPinnedWitnessNames[i];
  }
  return {};
}

std::string witness_label(const Attestation& att) {
  uint8_t pub[32];
  if (!hex_decode_n(trim(att.public_key_hex), pub, 32) || !valid_ed25519_point(pub)) return "invalid-key";
  const std::string hex = hex_encode(pub, 32);
  if (!trim(att.signature_v2_hex).empty()) {
    const std::string id = trim(att.witness_id);
    if (!id.empty()) return id;
    const std::string pinned = pinned_name(pub);
    if (!pinned.empty()) return pinned;
    return "key:" + hex.substr(0, 12);
  }
  const std::string pinned = pinned_name(pub);
  if (!pinned.empty()) return pinned;
  return "key:" + hex.substr(0, 12) + " (unverified v1 label)";
}

WitnessKeys parse_witness_keys(const std::string& csv) {
  WitnessKeys out;
  std::set<std::string> seen;
  size_t i = 0;
  while (i <= csv.size()) {
    const size_t comma = csv.find(',', i);
    std::string part = trim(csv.substr(i, comma == std::string::npos ? std::string::npos : comma - i));
    i = comma == std::string::npos ? csv.size() + 1 : comma + 1;
    if (part.empty()) continue;
    part = lower_ascii(part);
    uint8_t pub[32];
    if (!hex_decode_n(part, pub, 32) || !valid_ed25519_point(pub)) throw std::runtime_error("witness");
    if (!seen.insert(hex_encode(pub, 32)).second) continue;
    std::array<uint8_t, 32> key{};
    std::memcpy(key.data(), pub, 32);
    out.keys.push_back(key);
  }
  return out;
}

WitnessKeys default_witness_keys() {
  WitnessKeys out;
  for (const char* hex : kPinnedWitnesses) {
    std::array<uint8_t, 32> key{};
    if (!hex_decode_n(hex, key.data(), 32)) throw std::runtime_error("witness");
    out.keys.push_back(key);
  }
  return out;
}

std::string trusted_label(const Manifest& manifest, const std::array<uint8_t, 32>& digest,
                          const WitnessKeys& trusted) {
  std::set<std::string> seen;
  const size_t limit = std::min(manifest.attestations.size(), static_cast<size_t>(kMaxAttestations));
  for (size_t i = 0; i < limit; ++i) {
    const Attestation& att = manifest.attestations[i];
    uint8_t pub[32];
    if (!hex_decode_n(trim(att.public_key_hex), pub, 32) || !valid_ed25519_point(pub)) continue;
    const std::string hex = hex_encode(pub, 32);
    if (!seen.insert(hex).second) continue;
    bool allowed = false;
    for (const auto& key : trusted.keys) {
      if (std::memcmp(key.data(), pub, 32) == 0) allowed = true;
    }
    if (!allowed) continue;
    if (verify_attestation(att, digest)) return witness_label(att);
  }
  return {};
}

FileEntry parse_file(const Json& obj) {
  if (obj.kind != Json::Kind::Object) throw std::runtime_error("manifest");
  FileEntry file;
  file.path = need_string(obj, "path");
  file.size_bytes = need_i64(obj, "size_bytes");
  file.sha256 = need_string(obj, "sha256");
  file.pieces_root = opt_string(obj, "pieces_root");
  file.format = opt_string(obj, "format");
  if (file.size_bytes < 0 || !is_hex(file.sha256, 64)) throw std::runtime_error("manifest");
  if (!file.pieces_root.empty() && !is_hex(file.pieces_root, 64)) throw std::runtime_error("manifest");
  return file;
}

Security parse_security(const Json& obj) {
  if (obj.kind != Json::Kind::Object) throw std::runtime_error("manifest");
  Security security;
  security.status = opt_string(obj, "status");
  security.has_pickle = opt_bool(obj, "has_pickle_files");
  security.pickle_files = opt_strings(obj, "pickle_files");
  security.has_python = opt_bool(obj, "has_python_code");
  security.python_files = opt_strings(obj, "python_files");
  security.notes = opt_string(obj, "notes");
  return security;
}

Attestation parse_attestation(const Json& obj) {
  if (obj.kind != Json::Kind::Object) throw std::runtime_error("manifest");
  Attestation att;
  att.witness_id = opt_string(obj, "witness_id");
  att.public_key_hex = lower_ascii(need_string(obj, "public_key_hex"));
  att.signature_hex = lower_ascii(need_string(obj, "signature_hex"));
  att.signature_v2_hex = lower_ascii(opt_string(obj, "signature_v2_hex"));
  att.signed_at = normalize_time(need_string(obj, "signed_at"));
  return att;
}

Manifest parse_manifest_object(const Json& obj) {
  if (obj.kind != Json::Kind::Object) throw std::runtime_error("manifest");
  Manifest manifest;
  manifest.schema_version = need_string(obj, "schema_version");
  if (manifest.schema_version != "openface.manifest.v1") throw std::runtime_error("manifest");
  manifest.repo_id = need_string(obj, "repo_id");
  manifest.repo_type = need_string(obj, "repo_type");
  manifest.revision = need_string(obj, "revision");
  manifest.subset = opt_string(obj, "subset");
  manifest.include_prefixes = opt_strings(obj, "include_prefixes");
  manifest.part_index = opt_i64(obj, "part_index");
  manifest.part_total = opt_i64(obj, "part_total");
  manifest.upstream_url = opt_string(obj, "upstream_url");
  manifest.license = opt_string(obj, "license");
  manifest.tags = opt_strings(obj, "tags");
  manifest.total_size_bytes = need_i64(obj, "total_size_bytes");
  manifest.piece_length = need_i64(obj, "piece_length");
  manifest.infohash_v1 = need_string(obj, "infohash_v1");
  manifest.infohash_v2 = need_string(obj, "infohash_v2");
  manifest.magnet_uri = need_string(obj, "magnet_uri");
  manifest.webseeds = opt_strings(obj, "webseeds");
  manifest.trackers = opt_strings(obj, "trackers");
  const Json& files = need(obj, "files");
  if (files.kind != Json::Kind::Array || files.a.empty() || files.a.size() > 100000) {
    throw std::runtime_error("manifest");
  }
  for (const Json& item : files.a) manifest.files.push_back(parse_file(item));
  manifest.security = parse_security(need(obj, "security"));
  if (const Json* atts = obj.find("attestations")) {
    if (atts->kind != Json::Kind::Array) throw std::runtime_error("manifest");
    if (atts->a.size() > static_cast<size_t>(kMaxAttestations)) throw std::runtime_error("witness");
    for (const Json& item : atts->a) manifest.attestations.push_back(parse_attestation(item));
  }
  manifest.created_at = normalize_time(need_string(obj, "created_at"));
  if (manifest.total_size_bytes < 0 || manifest.piece_length <= 0) throw std::runtime_error("manifest");
  if (!is_hex(manifest.revision, 40) || !is_hex(manifest.infohash_v1, 40) || !is_hex(manifest.infohash_v2, 64)) {
    throw std::runtime_error("manifest");
  }
  return manifest;
}

Manifest parse_catalog(const std::string& body) {
  const Json root = parse_json(body);
  if (const Json* wrapped = root.find("manifest")) return parse_manifest_object(*wrapped);
  return parse_manifest_object(root);
}

std::string trim_slashes(std::string text) {
  while (!text.empty() && text.front() == '/') text.erase(text.begin());
  while (!text.empty() && text.back() == '/') text.pop_back();
  return text;
}

bool same_repo(std::string left, std::string right) {
  return lower_ascii(trim_slashes(std::move(left))) == lower_ascii(trim_slashes(std::move(right)));
}

// Reject a manifest that names a different repository than the one requested.
void require_repo(const Manifest& manifest, const std::string& repo) {
  if (lower_ascii(manifest.repo_type) != "model" || !same_repo(manifest.repo_id, repo)) {
    throw std::runtime_error("swap");
  }
}

struct VerifyResult {
  std::string label;
};

VerifyResult verify_manifest(const Manifest& manifest, bool enforce, const WitnessKeys& trusted, bool allow_unverified) {
  const std::array<uint8_t, 32> digest = canonical_digest(manifest);
  if (!allow_unverified && has_invalid_attestation(manifest, digest)) throw std::runtime_error("witness");
  if (!enforce) return VerifyResult{};
  const std::string label = trusted_label(manifest, digest, trusted);
  if (!label.empty()) return VerifyResult{label};
  if (allow_unverified) return VerifyResult{"unverified"};
  throw std::runtime_error("witness");
}

std::string sanitize_subset(const std::string& subset) {
  std::string text = trim(subset);
  while (!text.empty() && text.front() == '/') text.erase(text.begin());
  while (!text.empty() && text.back() == '/') text.pop_back();
  std::string out;
  bool dash = false;
  for (unsigned char c : text) {
    const bool ok = std::isalnum(c) || c == '.' || c == '_' || c == '-';
    if (ok) {
      out.push_back(static_cast<char>(c));
      dash = false;
    } else if (!dash) {
      out.push_back('-');
      dash = true;
    }
  }
  while (!out.empty() && (out.front() == '-' || out.front() == '.')) out.erase(out.begin());
  while (!out.empty() && (out.back() == '-' || out.back() == '.')) out.pop_back();
  return out;
}

std::string canonical_root(const std::string& repo, const std::string& subset, const std::string& revision) {
  const std::string trimmed = trim_slashes(repo);
  std::string safe;
  for (char c : trimmed) {
    if (c == '/') safe += "--";
    else safe.push_back(c);
  }
  const std::string sub = sanitize_subset(subset);
  if (!sub.empty()) safe += "--" + sub;
  std::string rev = trim(revision);
  if (rev.size() > 12) rev.resize(12);
  if (rev.empty()) return safe;
  return safe + "@" + rev;
}

bool safe_relative(const std::string& path) {
  if (path.empty() || path.front() == '/' || path.front() == '\\') return false;
  if (path.find('\\') != std::string::npos || path.find('\0') != std::string::npos) return false;
  size_t i = 0;
  while (i < path.size()) {
    const size_t slash = path.find('/', i);
    const std::string part = path.substr(i, slash == std::string::npos ? std::string::npos : slash - i);
    if (part.empty() || part == "." || part == "..") return false;
    if (slash == std::string::npos) break;
    i = slash + 1;
    if (i == path.size()) return false;
  }
  return true;
}

std::string path_escape(const std::string& segment) {
  static const char* kHex = "0123456789ABCDEF";
  std::string out;
  for (unsigned char c : segment) {
    const bool plain = std::isalnum(c) || c == '-' || c == '_' || c == '.' || c == '~';
    if (plain) out.push_back(static_cast<char>(c));
    else {
      out.push_back('%');
      out.push_back(kHex[c >> 4]);
      out.push_back(kHex[c & 0xf]);
    }
  }
  return out;
}

std::string escape_path(const std::string& path) {
  std::string out;
  size_t i = 0;
  while (i < path.size()) {
    const size_t slash = path.find('/', i);
    if (!out.empty()) out.push_back('/');
    out += path_escape(path.substr(i, slash == std::string::npos ? std::string::npos : slash - i));
    if (slash == std::string::npos) break;
    i = slash + 1;
  }
  return out;
}

std::string trim_right_slash(std::string text) {
  while (!text.empty() && text.back() == '/') text.pop_back();
  return text;
}

std::vector<std::string> file_urls(const Manifest& manifest, const FileEntry& file) {
  const std::string root = canonical_root(manifest.repo_id, manifest.subset, manifest.revision);
  std::vector<std::string> urls;
  auto add = [&](const std::string& url) {
    if (!url.empty() && std::find(urls.begin(), urls.end(), url) == urls.end()) urls.push_back(url);
  };
  for (const std::string& seed : manifest.webseeds) {
    const std::string base = trim_right_slash(trim(seed));
    if (base.empty()) continue;
    if (base.find("/ws/") != std::string::npos) add(base + "/" + root + "/" + file.path);
    else add(base + "/" + file.path);
  }
  add("https://huggingface.co/" + trim_slashes(manifest.repo_id) + "/resolve/" + path_escape(manifest.revision) +
      "/" + escape_path(file.path));
  return urls;
}

bool glob_match(const std::string& pattern, const std::string& text) {
  const size_t n = pattern.size();
  const size_t m = text.size();
  std::vector<char> dp((n + 1) * (m + 1), 0);
  auto at = [&](size_t i, size_t j) -> char& { return dp[i * (m + 1) + j]; };
  at(0, 0) = 1;
  for (size_t i = 1; i <= n; ++i) {
    if (pattern[i - 1] == '*') at(i, 0) = at(i - 1, 0);
    for (size_t j = 1; j <= m; ++j) {
      if (pattern[i - 1] == '*') at(i, j) = at(i - 1, j) || at(i, j - 1);
      else if (pattern[i - 1] == '?' || pattern[i - 1] == text[j - 1]) at(i, j) = at(i - 1, j - 1);
    }
  }
  return at(n, m) != 0;
}

bool wanted(const std::string& path, const std::vector<std::string>& includes) {
  if (includes.empty()) return true;
  for (const std::string& pattern : includes) {
    if (glob_match(pattern, path)) return true;
  }
  return false;
}

std::string hostname_of(const std::string& url) {
  std::string rest = url;
  if (rest.rfind("https://", 0) == 0) rest = rest.substr(8);
  else if (rest.rfind("http://", 0) == 0) rest = rest.substr(7);
  else return {};
  const size_t slash = rest.find('/');
  if (slash != std::string::npos) rest.resize(slash);
  const size_t at = rest.rfind('@');
  if (at != std::string::npos) return {};
  const size_t colon = rest.find(':');
  if (colon != std::string::npos) rest.resize(colon);
  return lower_ascii(rest);
}

bool official_gateway(const std::string& url) {
  const std::string host = hostname_of(url);
  if (host.empty()) return false;
  if (host == "openface.co" || host == "khhesi4kbuidv7rxsrvxhzfltwpfycnfhqu6ss2tlml347o7xlu5krid.onion") return true;
  const std::string suffix = ".openface.co";
  return host.size() > suffix.size() && host.compare(host.size() - suffix.size(), suffix.size(), suffix) == 0;
}

struct CurlGlobal {
  CurlGlobal() {
    if (curl_global_init(CURL_GLOBAL_DEFAULT) != 0) throw std::runtime_error("http");
  }
  ~CurlGlobal() { curl_global_cleanup(); }
};

struct CurlEasy {
  CURL* handle = nullptr;
  CurlEasy() {
    handle = curl_easy_init();
    if (!handle) throw std::runtime_error("http");
  }
  ~CurlEasy() { curl_easy_cleanup(handle); }
  CurlEasy(const CurlEasy&) = delete;
  CurlEasy& operator=(const CurlEasy&) = delete;
};

size_t write_string(char* ptr, size_t size, size_t nmemb, void* userdata) {
  const size_t n = size * nmemb;
  auto* out = static_cast<std::string*>(userdata);
  if (out->size() + n > kMaxManifest) return 0;
  out->append(ptr, n);
  return n;
}

struct FileWrite {
  int fd = -1;
  EVP_MD_CTX* sha = nullptr;
  int64_t got = 0;
  int64_t expect = 0;
  bool overflow = false;
};

size_t write_file(char* ptr, size_t size, size_t nmemb, void* userdata) {
  const size_t n = size * nmemb;
  auto* file = static_cast<FileWrite*>(userdata);
  if (file->expect >= 0 && file->got > file->expect - static_cast<int64_t>(n)) {
    file->overflow = true;
    return 0;
  }
  size_t wrote = 0;
  while (wrote < n) {
    const ssize_t rc = ::write(file->fd, ptr + wrote, n - wrote);
    if (rc < 0) {
      if (errno == EINTR) continue;
      return 0;
    }
    wrote += static_cast<size_t>(rc);
  }
  if (EVP_DigestUpdate(file->sha, ptr, n) != 1) return 0;
  file->got += static_cast<int64_t>(n);
  return n;
}

void set_common(CURL* handle, const std::string& url) {
  curl_easy_setopt(handle, CURLOPT_URL, url.c_str());
  curl_easy_setopt(handle, CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(handle, CURLOPT_MAXREDIRS, 10L);
  curl_easy_setopt(handle, CURLOPT_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(handle, CURLOPT_REDIR_PROTOCOLS_STR, "http,https");
  curl_easy_setopt(handle, CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(handle, CURLOPT_CONNECTTIMEOUT, 20L);
  curl_easy_setopt(handle, CURLOPT_LOW_SPEED_LIMIT, 1L);
  curl_easy_setopt(handle, CURLOPT_LOW_SPEED_TIME, 120L);
  curl_easy_setopt(handle, CURLOPT_USERAGENT, "llm-openface");
  curl_easy_setopt(handle, CURLOPT_FAILONERROR, 0L);
}

bool http_ok(CURL* handle) {
  long code = 0;
  curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &code);
  return code == 200;
}

std::string http_get(const std::string& url) {
  CurlEasy easy;
  std::string body;
  set_common(easy.handle, url);
  curl_easy_setopt(easy.handle, CURLOPT_TIMEOUT, 60L);
  curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, write_string);
  curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &body);
  const CURLcode rc = curl_easy_perform(easy.handle);
  if (rc != CURLE_OK || !http_ok(easy.handle)) throw std::runtime_error("http");
  return body;
}

struct Fetched {
  Manifest manifest;
  VerifyResult witness;
  std::string gateway;
};

std::pair<std::string, std::string> split_repo(const std::string& repo) {
  const std::string trimmed = trim_slashes(repo);
  const size_t slash = trimmed.find('/');
  if (slash == std::string::npos || slash == 0 || slash + 1 >= trimmed.size() ||
      trimmed.find('/', slash + 1) != std::string::npos) {
    throw std::runtime_error("repo");
  }
  const std::string org = trimmed.substr(0, slash);
  const std::string name = trimmed.substr(slash + 1);
  if (org == "." || org == ".." || name == "." || name == "..") throw std::runtime_error("repo");
  return {org, name};
}

std::string catalog_url(const std::string& gateway, const std::string& repo) {
  const auto parts = split_repo(repo);
  return trim_right_slash(gateway) + "/api/v1/repos/model/" + path_escape(parts.first) + "/" +
         path_escape(parts.second);
}

Fetched fetch_manifest(const std::string& repo, const std::string& revision, const std::string& gateway,
                       const WitnessKeys* override_keys, bool allow_unverified) {
  std::vector<std::string> gateways;
  if (gateway.empty()) {
    for (const char* mirror : kMirrors) gateways.emplace_back(mirror);
  } else {
    if (hostname_of(gateway).empty()) throw std::runtime_error("gateway");
    gateways.push_back(trim_right_slash(gateway));
  }
  std::string reason = "gateway";
  bool specific = false;
  for (const std::string& base : gateways) {
    std::string body;
    try {
      body = http_get(catalog_url(base, repo));
    } catch (const std::runtime_error&) {
      if (!specific) reason = "gateway";
      continue;
    }
    Manifest manifest;
    try {
      manifest = parse_catalog(body);
      require_repo(manifest, repo);
      if (!revision.empty() && lower_ascii(revision) != lower_ascii(manifest.revision)) {
        throw std::runtime_error("revision");
      }
    } catch (const std::runtime_error& error) {
      reason = error.what();
      specific = true;
      continue;
    }
    const bool enforce = override_keys != nullptr || official_gateway(base);
    const WitnessKeys defaults = override_keys == nullptr && enforce ? default_witness_keys() : WitnessKeys{};
    const WitnessKeys& keys = override_keys != nullptr ? *override_keys : defaults;
    try {
      VerifyResult witness = verify_manifest(manifest, enforce, keys, allow_unverified);
      return Fetched{std::move(manifest), std::move(witness), base};
    } catch (const std::runtime_error& error) {
      reason = error.what();
      specific = true;
    }
  }
  throw std::runtime_error(reason);
}

bool huggingface_host(const std::string& url) {
  const std::string host = hostname_of(url);
  return host == "huggingface.co" ||
         (host.size() > 16 && host.compare(host.size() - 16, 16, ".huggingface.co") == 0);
}

enum class DownloadStatus { Cached, Ok, Http, Hash, Size };

DownloadStatus download_one(const std::string& url, const std::filesystem::path& partial, int64_t expect,
                            const std::string& token, std::string& got_hash) {
  CurlEasy easy;
  const int fd = ::open(partial.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0644);
  if (fd < 0) throw std::runtime_error("write");
  EVP_MD_CTX* sha = EVP_MD_CTX_new();
  if (!sha || EVP_DigestInit_ex(sha, EVP_sha256(), nullptr) != 1) {
    EVP_MD_CTX_free(sha);
    ::close(fd);
    ::unlink(partial.c_str());
    throw std::runtime_error("hash");
  }
  FileWrite file{fd, sha, 0, expect, false};
  curl_slist* headers = nullptr;
  if (!token.empty() && huggingface_host(url)) {
    const std::string header = "Authorization: Bearer " + token;
    headers = curl_slist_append(headers, header.c_str());
    curl_easy_setopt(easy.handle, CURLOPT_HTTPHEADER, headers);
  }
  set_common(easy.handle, url);
  curl_easy_setopt(easy.handle, CURLOPT_WRITEFUNCTION, write_file);
  curl_easy_setopt(easy.handle, CURLOPT_WRITEDATA, &file);
  const CURLcode rc = curl_easy_perform(easy.handle);
  curl_slist_free_all(headers);
  std::array<uint8_t, 32> dig{};
  unsigned len = 32;
  const int final_ok = EVP_DigestFinal_ex(sha, dig.data(), &len);
  EVP_MD_CTX_free(sha);
  ::close(fd);
  if (final_ok != 1 || len != 32) {
    ::unlink(partial.c_str());
    throw std::runtime_error("hash");
  }
  got_hash = hex_encode(dig.data(), dig.size());
  if (file.overflow) {
    ::unlink(partial.c_str());
    return DownloadStatus::Size;
  }
  if (rc != CURLE_OK || !http_ok(easy.handle)) {
    ::unlink(partial.c_str());
    return DownloadStatus::Http;
  }
  if (file.got != expect) {
    ::unlink(partial.c_str());
    return DownloadStatus::Size;
  }
  return DownloadStatus::Ok;
}

void pull_files(const Manifest& manifest, const std::filesystem::path& out, const std::vector<std::string>& includes,
                const std::string& token) {
  std::filesystem::create_directories(out);
  std::vector<const FileEntry*> selected;
  for (const FileEntry& file : manifest.files) {
    if (!safe_relative(file.path)) throw std::runtime_error("path");
    if (wanted(file.path, includes)) selected.push_back(&file);
  }
  if (selected.empty()) throw std::runtime_error("include");
  if (manifest.security.has_pickle || manifest.security.has_python ||
      (manifest.security.status != "safe" && !manifest.security.status.empty())) {
    std::fprintf(stderr, "openface: SECURITY WARNING %s\n",
                 manifest.security.status.empty() ? "caution" : manifest.security.status.c_str());
  }
  int64_t total = 0;
  for (const FileEntry* file : selected) {
    const std::filesystem::path dest = out / file->path;
    std::filesystem::create_directories(dest.parent_path());
    bool cached = false;
    if (std::filesystem::exists(dest)) {
      const int fd = ::open(dest.c_str(), O_RDONLY | O_NOFOLLOW);
      if (fd >= 0) {
        struct stat st {};
        const bool regular = ::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size == file->size_bytes;
        ::close(fd);
        if (regular && lower_ascii(sha256_file(dest)) == lower_ascii(file->sha256)) cached = true;
      }
    }
    if (cached) {
      std::printf("file %s cached\n", file->path.c_str());
      total += file->size_bytes;
      continue;
    }
    const std::filesystem::path partial = dest.native() + ".partial";
    ::unlink(partial.c_str());
    DownloadStatus status = DownloadStatus::Http;
    if (file->size_bytes == 0) {
      const auto empty = sha256_bytes("", 0);
      if (hex_encode(empty.data(), empty.size()) != lower_ascii(file->sha256)) throw std::runtime_error("hash");
      const int fd = ::open(partial.c_str(), O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW, 0644);
      if (fd < 0) throw std::runtime_error("write");
      ::close(fd);
      status = DownloadStatus::Ok;
    } else {
      std::string got;
      for (const std::string& url : file_urls(manifest, *file)) {
        ::unlink(partial.c_str());
        status = download_one(url, partial, file->size_bytes, token, got);
        if (status == DownloadStatus::Ok && got == lower_ascii(file->sha256)) break;
        if (status == DownloadStatus::Ok) status = DownloadStatus::Hash;
        ::unlink(partial.c_str());
      }
    }
    if (status != DownloadStatus::Ok) {
      ::unlink(partial.c_str());
      if (status == DownloadStatus::Hash) throw std::runtime_error("hash");
      if (status == DownloadStatus::Size) throw std::runtime_error("size");
      throw std::runtime_error("http");
    }
    std::filesystem::rename(partial, dest);
    std::printf("file %s bytes %lld\n", file->path.c_str(), static_cast<long long>(file->size_bytes));
    total += file->size_bytes;
  }
  std::printf("wrote %s files %zu bytes %lld\n", out.c_str(), selected.size(), static_cast<long long>(total));
}

struct Options {
  std::string repo;
  std::string out;
  std::string revision;
  std::string gateway;
  std::vector<std::string> includes;
  std::string token;
  std::string witnesses;
  bool allow_unverified = false;
  bool saw_witnesses = false;
};

void usage() {
  std::fputs(
      "usage: openface pull REPO OUT_DIR [--revision HEX] [--gateway URL]\n"
      "                 [--include GLOB] [--hf-token TOKEN]\n"
      "                 [--trusted-witnesses HEX,HEX] [--allow-unverified]\n"
      "       openface resolve REPO [--revision HEX] [--gateway URL]\n"
      "                 [--trusted-witnesses HEX,HEX] [--allow-unverified]\n"
      "       openface self-test\n"
      "\n"
      "pull downloads one witnessed model snapshot from the OpenFace catalog.\n"
      "REPO is org/name. The digest is the Go encoding/json form of the manifest\n"
      "with tier 0 and no attestations. An official gateway must have a valid\n"
      "Ed25519 signature from a pinned witness. Each file is checked against its\n"
      "SHA-256. The directory is a Hugging Face snapshot hf import can read.\n"
      "WebSeeds are HTTPS. BitTorrent is not used.\n"
      "--revision HEX requires the catalog snapshot to be that 40-digit commit.\n"
      "--include GLOB keeps matching paths. Repeat it to keep more than one.\n"
      "A file already in OUT_DIR with the right size and SHA-256 is left in place.\n"
      "--allow-unverified accepts a manifest with no trusted signature.\n"
      "\n"
      "resolve prints the revision, the witness, and the archive size.\n"
      "self-test checks the canonical digest, the pinned signature, and path\n"
      "checks. It does not use the network.\n",
      stderr);
}

std::string flag_value(int& i, int argc, char** argv) {
  if (i + 1 >= argc) {
    usage();
    std::exit(2);
  }
  ++i;
  return argv[i];
}

Options parse_options(int argc, char** argv, bool want_out) {
  Options opt;
  if (const char* env = std::getenv("HF_TOKEN")) opt.token = env;
  std::vector<std::string> positionals;
  for (int i = 0; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--revision") {
      opt.revision = flag_value(i, argc, argv);
    } else if (arg == "--gateway") {
      opt.gateway = flag_value(i, argc, argv);
    } else if (arg == "--include") {
      opt.includes.push_back(flag_value(i, argc, argv));
    } else if (arg == "--hf-token") {
      opt.token = flag_value(i, argc, argv);
    } else if (arg == "--trusted-witnesses") {
      opt.witnesses = flag_value(i, argc, argv);
      opt.saw_witnesses = true;
    } else if (arg == "--allow-unverified") {
      opt.allow_unverified = true;
    } else if (arg.rfind("--", 0) == 0) {
      usage();
      std::exit(2);
    } else {
      positionals.push_back(arg);
    }
  }
  if (want_out) {
    if (positionals.size() != 2) {
      usage();
      std::exit(2);
    }
    opt.repo = positionals[0];
    opt.out = positionals[1];
  } else if (positionals.size() != 1) {
    usage();
    std::exit(2);
  } else {
    opt.repo = positionals[0];
  }
  if (!opt.includes.empty() && !want_out) {
    usage();
    std::exit(2);
  }
  split_repo(opt.repo);
  if (!opt.revision.empty() && !is_hex(opt.revision, 40)) throw std::runtime_error("revision");
  return opt;
}

const WitnessKeys* witness_override(const Options& opt, WitnessKeys& storage) {
  std::string csv = opt.witnesses;
  if (!opt.saw_witnesses) {
    if (const char* env = std::getenv("OPENFACE_TRUSTED_WITNESSES")) csv = env;
  }
  if (csv.empty() && !opt.saw_witnesses) return nullptr;
  storage = parse_witness_keys(csv);
  return &storage;
}

void print_repo(const Fetched& fetched) {
  std::printf("repo %s revision %s witness %s bytes %lld files %zu security %s\n",
              fetched.manifest.repo_id.c_str(), fetched.manifest.revision.c_str(),
              fetched.witness.label.empty() ? "unpinned" : fetched.witness.label.c_str(),
              static_cast<long long>(fetched.manifest.total_size_bytes), fetched.manifest.files.size(),
              fetched.manifest.security.status.c_str());
}

void require_eq(bool cond, const char* what) {
  if (!cond) throw std::runtime_error(what);
}

std::string read_text(const std::filesystem::path& path) {
  const int fd = ::open(path.c_str(), O_RDONLY);
  if (fd < 0) throw std::runtime_error("read");
  std::string out;
  char buf[1 << 15];
  while (true) {
    const ssize_t n = ::read(fd, buf, sizeof(buf));
    if (n < 0) {
      if (errno == EINTR) continue;
      ::close(fd);
      throw std::runtime_error("read");
    }
    if (n == 0) break;
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

int self_test() {
  const std::string expected =
      "{\"schema_version\":\"openface.manifest.v1\",\"repo_id\":\"org/name\",\"repo_type\":\"model\","
      "\"revision\":\"abcdefabcdefabcdefabcdefabcdefabcdefabcd\",\"subset\":\"eng/Latn\","
      "\"include_prefixes\":[\"data/eng/\"],\"part_index\":2,\"part_total\":4,"
      "\"upstream_url\":\"https://example.com/a?b=1\\u0026c=2\",\"license\":\"apache-2.0\",\"tier\":0,"
      "\"tags\":[\"a\\u0026b\"],\"total_size_bytes\":10,\"piece_length\":262144,\"infohash_v1\":\"aa\","
      "\"infohash_v2\":\"bb\",\"magnet_uri\":\"magnet:?xt=1\\u0026xt=2\","
      "\"webseeds\":[\"https://openface.co/ws/model/org/name/rev/\"],"
      "\"trackers\":[\"udp://tracker.example:6969/announce\"],"
      "\"files\":[{\"path\":\"config.json\",\"size_bytes\":3,\"sha256\":\"abc\",\"format\":\"json\"}],"
      "\"security\":{\"status\":\"caution_pickle\",\"has_pickle_files\":true,\"pickle_files\":[\"model.bin\"],"
      "\"has_python_code\":true,\"python_files\":[\"x.py\"],\"notes\":\"see\"},"
      "\"created_at\":\"2026-12-11T07:59:02Z\"}";
  Manifest synthetic;
  synthetic.schema_version = "openface.manifest.v1";
  synthetic.repo_id = "org/name";
  synthetic.repo_type = "model";
  synthetic.revision = "abcdefabcdefabcdefabcdefabcdefabcdefabcd";
  synthetic.subset = "eng/Latn";
  synthetic.include_prefixes = {"data/eng/"};
  synthetic.part_index = 2;
  synthetic.part_total = 4;
  synthetic.upstream_url = "https://example.com/a?b=1&c=2";
  synthetic.license = "apache-2.0";
  synthetic.tags = {"a&b"};
  synthetic.total_size_bytes = 10;
  synthetic.piece_length = 262144;
  synthetic.infohash_v1 = "aa";
  synthetic.infohash_v2 = "bb";
  synthetic.magnet_uri = "magnet:?xt=1&xt=2";
  synthetic.webseeds = {"https://openface.co/ws/model/org/name/rev/"};
  synthetic.trackers = {"udp://tracker.example:6969/announce"};
  synthetic.files.push_back(FileEntry{"config.json", 3, "abc", "", "json"});
  synthetic.security.status = "caution_pickle";
  synthetic.security.has_pickle = true;
  synthetic.security.pickle_files = {"model.bin"};
  synthetic.security.has_python = true;
  synthetic.security.python_files = {"x.py"};
  synthetic.security.notes = "see";
  synthetic.created_at = normalize_time("2026-12-11T09:59:02+02:00");
  require_eq(canonical_json(synthetic) == expected, "canonical");
  require_eq(normalize_time("2026-12-11T07:59:02.9Z") == "2026-12-11T07:59:02Z", "time");
  require_eq(canonical_root("Qwen/Qwen3-0.6B", "", "c1899de289a04d12100db370d81485cdf75e47ca") ==
                 "Qwen--Qwen3-0.6B@c1899de289a0",
             "root");
  require_eq(sanitize_subset("eng/Latn") == "eng-Latn", "subset");
  require_eq(!safe_relative("../x") && !safe_relative("/etc/passwd") && !safe_relative("foo\\bar") &&
                 !safe_relative("foo//bar") && safe_relative("config.json") && safe_relative("a/b.txt"),
             "path");
  require_eq(glob_match("*config.json", "config.json") && glob_match("*Q4_K_M*.gguf", "foo/bar-Q4_K_M.gguf") &&
                 !glob_match("*config.json", "model.safetensors"),
             "include");
  require_eq(path_escape("a b") == "a%20b" && path_escape("Qwen3-0.6B") == "Qwen3-0.6B", "escape");
  const auto empty = sha256_bytes("", 0);
  require_eq(hex_encode(empty.data(), empty.size()) ==
                 "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
             "hash");
  uint8_t small[32] = {1};
  require_eq(!valid_ed25519_point(small), "small-order");

  const std::filesystem::path fixture =
      std::filesystem::path(OPENFACE_FIXTURE_DIR) / "openface" / "qwen3-0.6b.json";
  const Manifest live = parse_catalog(read_text(fixture));
  require_eq(live.repo_id == "Qwen/Qwen3-0.6B", "fixture");
  require_eq(live.attestations.size() == 1 && trim(live.attestations[0].signature_v2_hex).empty(), "fixture");
  const std::array<uint8_t, 32> digest = canonical_digest(live);
  require_eq(hex_encode(digest.data(), digest.size()) ==
                 "042e2bd1b3ca25a9bcd09f9c7a0e1316c21cec8eec252d415937597fb14d6094",
             "digest");
  const WitnessKeys keys = default_witness_keys();
  const VerifyResult verified = verify_manifest(live, true, keys, false);
  require_eq(verified.label == "openface-epyc-datasets", "witness");
  Manifest swapped = live;
  swapped.repo_id = "other/model";
  bool rejected = false;
  try {
    verify_manifest(swapped, true, keys, false);
  } catch (const std::runtime_error& error) {
    rejected = std::string(error.what()) == "witness";
  }
  require_eq(rejected, "tamper");
  const FileEntry* config = nullptr;
  for (const FileEntry& file : live.files) {
    if (file.path == "config.json") config = &file;
  }
  require_eq(config != nullptr, "fixture");
  const std::vector<std::string> urls = file_urls(live, *config);
  require_eq(!urls.empty() &&
                 urls[0] ==
                     "https://openface.co/ws/model/Qwen/Qwen3-0.6B/c1899de289a04d12100db370d81485cdf75e47ca/"
                     "Qwen--Qwen3-0.6B@c1899de289a0/config.json",
             "webseed");
  bool saw_hf = false;
  for (const std::string& url : urls) {
    if (url ==
        "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca/config.json") {
      saw_hf = true;
    }
  }
  require_eq(saw_hf, "webseed");
  std::printf("self-test ok\n");
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      usage();
      return 2;
    }
    const std::string cmd = argv[1];
    if (cmd == "self-test") {
      if (argc != 2) {
        usage();
        return 2;
      }
      return self_test();
    }
    if (cmd != "pull" && cmd != "resolve") {
      usage();
      return 2;
    }
    const Options opt = parse_options(argc - 2, argv + 2, cmd == "pull");
    CurlGlobal curl;
    WitnessKeys storage;
    const WitnessKeys* override_keys = witness_override(opt, storage);
    const Fetched fetched = fetch_manifest(opt.repo, opt.revision, opt.gateway, override_keys, opt.allow_unverified);
    print_repo(fetched);
    if (opt.allow_unverified && fetched.witness.label == "unverified") {
      std::fprintf(stderr, "openface: SECURITY WARNING unverified\n");
    }
    if (cmd == "pull") pull_files(fetched.manifest, opt.out, opt.includes, opt.token);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "openface: %s\n", error.what());
    return 1;
  }
}
