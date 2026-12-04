// Minimal JSON & Safetensor reader for offline C++ converter & verifier (zero external deps).
#pragma once
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "common/check.h"

namespace q4 {

struct JsonVal {
  enum Type { kNull, kBool, kNum, kStr, kArr, kObj } type = kNull;
  bool b = false;
  double num = 0.0;
  int64_t i64 = 0;
  std::string str;
  std::vector<JsonVal> arr;
  std::map<std::string, JsonVal> obj;

  const JsonVal& at(const std::string& k) const {
    auto it = obj.find(k);
    Q4_CHECK(it != obj.end(), "Missing JSON key: %s", k.c_str());
    return it->second;
  }
  bool has(const std::string& k) const { return obj.find(k) != obj.end(); }
  int64_t get_int(const std::string& k, int64_t def) const {
    auto it = obj.find(k);
    return (it == obj.end() || it->second.type == kNull) ? def : it->second.i64;
  }
  double get_num(const std::string& k, double def) const {
    auto it = obj.find(k);
    return (it == obj.end() || it->second.type == kNull) ? def : it->second.num;
  }
};

class JsonParser {
 public:
  explicit JsonParser(const std::string& s) : s_(s), pos_(0) {}

  JsonVal parse() {
    skip_ws();
    return parse_val();
  }

 private:
  const std::string& s_;
  size_t pos_;

  void skip_ws() {
    while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) pos_++;
  }
  char peek() {
    skip_ws();
    Q4_CHECK(pos_ < s_.size(), "Unexpected EOF in JSON");
    return s_[pos_];
  }
  char get() {
    char c = peek();
    pos_++;
    return c;
  }

  std::string parse_str() {
    Q4_CHECK(get() == '"', "Expected '\"'");
    std::string out;
    while (pos_ < s_.size()) {
      char c = s_[pos_++];
      if (c == '"') return out;
      if (c == '\\') {
        Q4_CHECK(pos_ < s_.size(), "Bad escape");
        char e = s_[pos_++];
        switch (e) {
          case '"': out.push_back('"'); break;
          case '\\': out.push_back('\\'); break;
          case '/': out.push_back('/'); break;
          case 'b': out.push_back('\b'); break;
          case 'f': out.push_back('\f'); break;
          case 'n': out.push_back('\n'); break;
          case 'r': out.push_back('\r'); break;
          case 't': out.push_back('\t'); break;
          case 'u': pos_ += 4; out.push_back('?'); break;
          default: out.push_back(e); break;
        }
      } else {
        out.push_back(c);
      }
    }
    die("Unterminated JSON string");
  }

  JsonVal parse_val() {
    char c = peek();
    if (c == '"') {
      JsonVal v; v.type = JsonVal::kStr; v.str = parse_str(); return v;
    }
    if (c == '{') {
      get();
      JsonVal v; v.type = JsonVal::kObj;
      if (peek() == '}') { get(); return v; }
      for (;;) {
        std::string k = parse_str();
        Q4_CHECK(get() == ':', "Expected ':'");
        v.obj[std::move(k)] = parse_val();
        char sep = get();
        if (sep == '}') break;
        Q4_CHECK(sep == ',', "Expected ',' or '}'");
      }
      return v;
    }
    if (c == '[') {
      get();
      JsonVal v; v.type = JsonVal::kArr;
      if (peek() == ']') { get(); return v; }
      for (;;) {
        v.arr.push_back(parse_val());
        char sep = get();
        if (sep == ']') break;
        Q4_CHECK(sep == ',', "Expected ',' or ']'");
      }
      return v;
    }
    if (c == 't') { pos_ += 4; JsonVal v; v.type = JsonVal::kBool; v.b = true; return v; }
    if (c == 'f') { pos_ += 5; JsonVal v; v.type = JsonVal::kBool; v.b = false; return v; }
    if (c == 'n') { pos_ += 4; JsonVal v; v.type = JsonVal::kNull; return v; }
    // Number
    size_t start = pos_;
    while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                s_[pos_] == '-' || s_[pos_] == '+' || s_[pos_] == '.' ||
                                s_[pos_] == 'e' || s_[pos_] == 'E')) {
      pos_++;
    }
    std::string tok = s_.substr(start, pos_ - start);
    JsonVal v; v.type = JsonVal::kNum;
    v.num = std::strtod(tok.c_str(), nullptr);
    v.i64 = std::strtoll(tok.c_str(), nullptr, 10);
    return v;
  }
};

inline JsonVal read_json_file(const std::string& path) {
  std::ifstream f(path);
  Q4_CHECK(f.good(), "Cannot open JSON file: %s", path.c_str());
  std::stringstream ss;
  ss << f.rdbuf();
  return JsonParser(ss.str()).parse();
}

struct STTensorInfo {
  std::string shard;
  std::string dtype;
  std::vector<uint64_t> shape;
  uint64_t data_off = 0;
  uint64_t nbytes = 0;
};

class SafetensorCkpt {
 public:
  explicit SafetensorCkpt(const std::string& dir) : dir_(dir) {
    JsonVal idx = read_json_file(dir_ + "/model.safetensors.index.json");
    const auto& wm = idx.at("weight_map").obj;
    std::map<std::string, bool> shards;
    for (const auto& kv : wm) shards[kv.second.str] = true;
    for (const auto& skv : shards) {
      std::string spath = dir_ + "/" + skv.first;
      int fd = open(spath.c_str(), O_RDONLY);
      Q4_CHECK(fd >= 0, "Cannot open shard %s", spath.c_str());
      uint64_t hdr_len = 0;
      Q4_CHECK(pread(fd, &hdr_len, 8, 0) == 8, "Short header read %s", spath.c_str());
      std::string hdr_str(hdr_len, '\0');
      Q4_CHECK(pread(fd, hdr_str.data(), hdr_len, 8) == (ssize_t)hdr_len, "Short JSON header %s", spath.c_str());
      close(fd);
      JsonVal h = JsonParser(hdr_str).parse();
      for (const auto& tkv : h.obj) {
        if (tkv.first == "__metadata__") continue;
        STTensorInfo info;
        info.shard = skv.first;
        info.dtype = tkv.second.at("dtype").str;
        for (const auto& sv : tkv.second.at("shape").arr) info.shape.push_back((uint64_t)sv.i64);
        uint64_t o0 = (uint64_t)tkv.second.at("data_offsets").arr[0].i64;
        uint64_t o1 = (uint64_t)tkv.second.at("data_offsets").arr[1].i64;
        info.data_off = 8 + hdr_len + o0;
        info.nbytes = o1 - o0;
        tensors_[tkv.first] = std::move(info);
      }
    }
  }

  bool has(const std::string& name) const { return tensors_.find(name) != tensors_.end(); }
  const STTensorInfo& info(const std::string& name) const {
    auto it = tensors_.find(name);
    Q4_CHECK(it != tensors_.end(), "Missing checkpoint tensor: %s", name.c_str());
    return it->second;
  }
  const std::map<std::string, STTensorInfo>& all() const { return tensors_; }

  // Read tensor bytes using pread + POSIX_FADV_DONTNEED so we never bloat GB10 unified page cache!
  void read_bytes(const std::string& name, void* dst) const {
    const auto& inf = info(name);
    std::string spath = dir_ + "/" + inf.shard;
    int fd = open(spath.c_str(), O_RDONLY);
    Q4_CHECK(fd >= 0, "open %s failed", spath.c_str());
    uint8_t* p = static_cast<uint8_t*>(dst);
    uint64_t rem = inf.nbytes, off = inf.data_off;
    while (rem > 0) {
      size_t chunk = rem > (64ULL << 20) ? (64ULL << 20) : rem;
      ssize_t r = pread(fd, p, chunk, off);
      Q4_CHECK(r > 0, "pread %s failed", name.c_str());
      p += r;
      off += r;
      rem -= r;
    }
    posix_fadvise(fd, inf.data_off & ~4095ULL, (inf.nbytes + 8191ULL) & ~4095ULL, POSIX_FADV_DONTNEED);
    close(fd);
  }

 private:
  std::string dir_;
  std::map<std::string, STTensorInfo> tensors_;
};

inline bool is_prime_u64(uint64_t v) {
  if (v < 2) return false;
  if (v % 2 == 0) return v == 2;
  for (uint64_t d = 3; d * d <= v; d += 2) {
    if (v % d == 0) return false;
  }
  return true;
}

inline uint64_t nth_prime_after_u64(uint64_t start, uint64_t count) {
  uint64_t p = start;
  for (uint64_t i = 0; i < count; ++i) {
    p++;
    while (!is_prime_u64(p)) p++;
  }
  return p;
}

}  // namespace q4
