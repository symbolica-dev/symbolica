#include "firefly/Reconstructor.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <set>
#include <stdexcept>
#include <type_traits>

using namespace firefly;
using Clock = std::chrono::steady_clock;
constexpr uint64_t check_prime = 2305843009213693951ULL;

class Oracle : public BlackBoxBase<Oracle> {
public:
  ShuntingYardParser parser;
  uint64_t probes = 0;
  std::set<uint64_t> primes;
  Oracle(const std::string &path, const std::vector<std::string> &vars)
      : parser(path, vars, false, false, true) {}
  template <typename T> std::vector<T> operator()(const std::vector<T> &x) {
    if constexpr (std::is_same_v<T, FFInt>)
      ++probes;
    else
      probes += x.front().vec.size();
    return parser.evaluate_pre(x);
  }
  void prime_changed() {
    primes.insert(FFInt::p);
    parser.precompute_tokens();
  }
};

double seconds(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

int main(int argc, char **argv) {
  if (argc < 5)
    throw std::invalid_argument("mode input points vars...");
  std::string mode = argv[1];
  const bool four = mode.back() == '4';
  if (four)
    mode.pop_back();
  if (mode != "eval" && mode != "none" && mode != "shift" && mode != "factor" &&
      mode != "shift-factor")
    throw std::invalid_argument("unknown FireFly mode");
  std::vector<std::string> vars(argv + 4, argv + argc);
  FFInt::set_new_prime(check_prime);
  std::ifstream input(argv[3]);
  std::vector<std::vector<FFInt>> points;
  uint64_t value;
  while (input >> value) {
    std::vector<FFInt> point{FFInt(value)};
    while (point.size() < vars.size()) {
      if (!(input >> value))
        throw std::runtime_error("incomplete point");
      point.emplace_back(value);
    }
    points.push_back(std::move(point));
  }
  if (points.empty())
    throw std::runtime_error("no check points");

  const auto start = Clock::now();
  Oracle box(argv[2], vars);
  std::vector<uint64_t> values;
  double setup, elapsed;
  if (mode == "eval") {
    box.parser.precompute_tokens();
    values.reserve(points.size());
    setup = seconds(start);
    const auto eval_start = Clock::now();
    size_t i = 0;
    if (four) {
      std::vector<FFIntVec<4>> args(vars.size());
      for (; i + 4 <= points.size(); i += 4) {
        for (size_t v = 0; v < vars.size(); ++v)
          for (size_t lane = 0; lane < 4; ++lane)
            args[v][lane] = points[i + lane][v];
        auto result = box.parser.evaluate_pre(args).at(0);
        for (const auto &v : result.vec)
          values.push_back(v.n);
      }
    }
    for (; i < points.size(); ++i)
      values.push_back(box.parser.evaluate_pre(points[i]).at(0).n);
    elapsed = seconds(eval_start);
  } else {
    setup = seconds(start);
    const auto rec_start = Clock::now();
    Reconstructor<Oracle> rec(vars.size(), 1, four ? 4 : 1, box, 0);
    if (mode == "shift" || mode == "shift-factor")
      rec.enable_shift_scan();
    if (mode == "factor" || mode == "shift-factor")
      rec.enable_factor_scan();
    rec.reconstruct();
    auto result = rec.get_result().at(0);
    elapsed = seconds(rec_start);
    if (box.primes.count(check_prime))
      throw std::runtime_error("verification prime was used");
    FFInt::set_new_prime(check_prime);
    box.parser.precompute_tokens();
    ShuntingYardParser recovered(
        std::vector<std::string>{result.to_string(vars)}, vars, false, false,
        true);
    recovered.precompute_tokens();
    for (const auto &point : points) {
      auto v = recovered.evaluate_pre(point).at(0);
      if (v != box.parser.evaluate_pre(point).at(0))
        throw std::runtime_error("wrong reconstruction");
      values.push_back(v.n);
    }
  }
  std::ofstream output("values.txt");
  for (auto v : values)
    output << v << '\n';
  std::cout << std::setprecision(12) << "RESULT " << setup << ' ' << elapsed
            << ' ' << (mode == "eval" ? points.size() : box.probes) << ' '
            << (mode == "eval" ? 1 : box.primes.size()) << '\n';
}
