#include "rcar_model/logging.hpp"

#include <spdlog/cfg/env.h>
#include <spdlog/sinks/stdout_color_sinks.h>

#include <mutex>

namespace rcar_model::detail
{

std::shared_ptr<spdlog::logger> & logger()
{
  static std::shared_ptr<spdlog::logger> instance = [] {
    spdlog::cfg::load_env_levels();
    auto existing = spdlog::get("rcar_model");
    if (existing) return existing;
    auto created = spdlog::stdout_color_mt("rcar_model");
    created->set_pattern("[%Y-%m-%d %H:%M:%S.%e] [%n] [%^%l%$] %v");
    return created;
  }();
  return instance;
}

}  // namespace rcar_model::detail
