// A0 native adelic bridge integration (Strata q4-lite native path).
#pragma once
#include <string>
namespace strata { namespace q4lite {
// Solves p b r c / A rows / rhs from text over Z/p^b and returns a verified JSON
// certificate string (or empty string with err set on unsupported input).
std::string adelic_solve_text(const std::string& text, std::string& err);
}}
