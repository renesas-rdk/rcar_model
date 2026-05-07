#pragma once

#include <spdlog/spdlog.h>

#include <memory>

namespace rcar_model::detail
{

std::shared_ptr<spdlog::logger> & logger();

}  // namespace rcar_model::detail

#define MODEL_INFO(...) ::rcar_model::detail::logger()->info(__VA_ARGS__)
#define MODEL_DEBUG(...) ::rcar_model::detail::logger()->debug(__VA_ARGS__)
#define MODEL_WARN(...) ::rcar_model::detail::logger()->warn(__VA_ARGS__)
#define MODEL_ERROR(...) ::rcar_model::detail::logger()->error(__VA_ARGS__)
