#ifndef COLLECTIONS_H_
#define COLLECTIONS_H_

#include <chrono>

#include "config.h"
#include "stream_helpers.h"

using nanoseconds = std::chrono::duration<std::int64_t, std::nano>;
using nanosecond_time = std::chrono::time_point<std::chrono::high_resolution_clock, nanoseconds>;

class streamed_inputs {
 public:
  struct data {
    InputData input;
    // rcar_model: dead at runtime (workspace always builds with LIVE_CAMERA
    // so the file-streaming path is compiled out), but kept for upstream
    // refresh compatibility.
    std::vector<fs::path> files;
    std::size_t cur_file_idx{};
    nanoseconds preproc_ns;
    nanoseconds postproc_ns;
    nanoseconds inference_ns;
  };

 private:
  std::unordered_map<std::string, data> _data{};

 public:
  [[nodiscard]] decltype(_data)::iterator begin() { return _data.begin(); }
  [[nodiscard]] decltype(_data)::iterator end() { return _data.end(); }
  [[nodiscard]] decltype(_data)::const_iterator begin() const { return _data.begin(); }
  [[nodiscard]] decltype(_data)::const_iterator end() const { return _data.end(); }
  [[nodiscard]] decltype(_data)::size_type size() const { return _data.size(); }

  [[nodiscard]] data& at(std::string const& name) { return _data.at(name); }
  [[nodiscard]] data const& at(std::string const& name) const { return _data.at(name); }

  [[nodiscard]] bool contains(std::string const& name) const { return _data.count(name) > 0; }

  streamed_inputs() = default;
  streamed_inputs(config const& conf);
};

class modules {
  std::unordered_map<std::string, RcarModule> _data{};

 public:
  [[nodiscard]] decltype(_data)::iterator begin() { return _data.begin(); }
  [[nodiscard]] decltype(_data)::iterator end() { return _data.end(); }
  [[nodiscard]] decltype(_data)::const_iterator begin() const { return _data.begin(); }
  [[nodiscard]] decltype(_data)::const_iterator end() const { return _data.end(); }
  [[nodiscard]] decltype(_data)::size_type size() const { return _data.size(); }

  [[nodiscard]] RcarModule& at(std::string const& name) { return _data.at(name); }
  [[nodiscard]] RcarModule const& at(std::string const& name) const { return _data.at(name); }

  [[nodiscard]] bool contains(std::string const& name) const { return _data.count(name) > 0; }

  void setup_connection(config const& conf, streamed_inputs& stream_data,
                        config::connection const& conn);

  modules(config const& conf);
  // rcar_model addition: drop the static output_infos() entries this graph
  // populated so a second start_graph() doesn't see dangling RcarModule
  // pointers.
  ~modules();
};

#endif
