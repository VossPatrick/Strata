// A0 native adelic bridge integration (Strata q4-lite native path).
#pragma once
#include <string>
namespace strata { namespace q4lite {
// Solves p b r c / A rows / rhs from text over Z/p^b and returns a verified JSON
// certificate string (or empty string with err set on unsupported input).
std::string adelic_solve_text(const std::string& text, std::string& err);
// M2/A4 native causal visible-prefix affine parser -> in-process A0 certificates.
// Input: visible typed prefix lines (unsigned affine subset, assert equalities).
// Output: JSON array of per-step traces (prefix hash, constraints, A0 cert, facts, abstain).
std::string causal_solve_text(const std::string& text, std::string& err);
// Extract the last known value of a named variable from the causal trace (A0 verified).
bool causal_known_value(const std::string& text, const std::string& var, unsigned long long& value, std::string& err);
}}
