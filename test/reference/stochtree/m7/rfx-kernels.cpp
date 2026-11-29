// Evaluate one random-effects update of StochTree 0.4.5 with the Eigen the
// engine vendors, for the P0 fixtures of milestone M7 (part 3).
//
// The expressions below are copied from StochTree, tag v0.4.5, commit
// 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b (src/random_effects.cpp,
// MultivariateRegressionRandomEffectsModel::WorkingParameterMean,
// WorkingParameterVariance, GroupParameterMean, GroupParameterVariance,
// VarianceComponentScale, RandomEffectsTracker::ResetFromSample,
// RandomEffectsContainer::Predict; include/stochtree/random_effects.h,
// AddCurrentPredictionToResidual and SubtractNewPredictionFromResidual;
// include/stochtree/normal_sampler.h, MultivariateNormalSampler::SampleEigen),
// Copyright (c) 2023-2025 stochtree authors, MIT License. They are compiled
// as the engine compiles them (build-m7-kernels.sh: R's C++17 compiler and
// flags with -ffp-contract=off), with the standard normals supplied instead
// of drawn. This program is test tooling; nothing in the package is built
// from it.
//
// Input (stdin, little-endian): int32 count, then per case the doubles
// k, G, n, sigma2, then X (n*k, column-major), group (n, zero-based internal
// group numbers), residual (n), previous prediction (n), alpha (k), xi (k*G,
// column-major), Sigma_alpha (k*k), Sigma_xi (k*k), prior scale, and the
// standard normals (k per group in group order, then k for alpha).
// Output (stdout), per case, doubles: for every group, mean (k), covariance
// (k*k) and draw (k); then the working parameter's mean (k), covariance (k*k)
// and draw (k); the variance scales (k); the residual after the update (n);
// the new predictions (n); the reset residual (n, ResetFromSample from the
// state after the update with the residual after the update); and the
// container's prediction (n).
#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

static double read_double() {
  double x;
  if (std::fread(&x, sizeof(double), 1, stdin) != 1) std::abort();
  return x;
}

static void write_double(double x) { std::fwrite(&x, sizeof(double), 1, stdout); }

static Eigen::VectorXd sample_eigen(Eigen::VectorXd& mean, Eigen::MatrixXd& covariance,
                                    const Eigen::VectorXd& std_norm_vec) {
  Eigen::LLT<Eigen::MatrixXd> decomposition(covariance);
  Eigen::MatrixXd covariance_chol = decomposition.matrixL();
  return mean + covariance_chol * std_norm_vec;
}

int main() {
  int32_t count;
  if (std::fread(&count, sizeof(int32_t), 1, stdin) != 1) return 1;
  for (int32_t c = 0; c < count; c++) {
    int k = static_cast<int>(read_double());
    int G = static_cast<int>(read_double());
    int n = static_cast<int>(read_double());
    double global_variance = read_double();
    Eigen::MatrixXd X(n, k);
    for (int j = 0; j < k; j++) for (int i = 0; i < n; i++) X(i, j) = read_double();
    std::vector<int> group(n);
    for (int i = 0; i < n; i++) group[i] = static_cast<int>(read_double());
    Eigen::VectorXd y(n), prediction(n);
    for (int i = 0; i < n; i++) y(i) = read_double();
    for (int i = 0; i < n; i++) prediction(i) = read_double();
    Eigen::VectorXd working_parameter_(k);
    for (int i = 0; i < k; i++) working_parameter_(i) = read_double();
    Eigen::MatrixXd group_parameters_(k, G);
    for (int j = 0; j < G; j++) for (int i = 0; i < k; i++) group_parameters_(i, j) = read_double();
    Eigen::MatrixXd working_parameter_covariance_(k, k), group_parameter_covariance_(k, k);
    for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) working_parameter_covariance_(i, j) = read_double();
    for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) group_parameter_covariance_(i, j) = read_double();
    double variance_prior_scale_ = read_double();
    std::vector<Eigen::VectorXd> z(G + 1, Eigen::VectorXd(k));
    for (int g = 0; g <= G; g++) for (int i = 0; i < k; i++) z[g](i) = read_double();

    // The tracker's observation lists: ascending observation order per group.
    std::vector<std::vector<int>> members(G);
    for (int i = 0; i < n; i++) members[group[i]].push_back(i);

    // AddCurrentPredictionToResidual
    for (int i = 0; i < n; i++) y(i) = y(i) + prediction(i);

    // SampleGroupParameters
    for (int g = 0; g < G; g++) {
      Eigen::VectorXd alpha = working_parameter_;
      Eigen::MatrixXd posterior_denominator = group_parameter_covariance_.inverse();
      Eigen::VectorXd posterior_numerator = Eigen::VectorXd::Zero(k);
      Eigen::MatrixXd X_group = X(members[g], Eigen::all);
      Eigen::VectorXd y_group = y(members[g], Eigen::all);
      posterior_denominator += ((alpha).asDiagonal() * X_group.transpose() * X_group * (alpha).asDiagonal()) / (global_variance);
      posterior_numerator += (alpha).asDiagonal() * X_group.transpose() * y_group / global_variance;
      Eigen::VectorXd mean = posterior_denominator.inverse() * posterior_numerator;
      Eigen::MatrixXd posterior_denominator2 = group_parameter_covariance_.inverse();
      posterior_denominator2 += ((alpha).asDiagonal() * X_group.transpose() * X_group * (alpha).asDiagonal()) / (global_variance);
      Eigen::MatrixXd covariance = posterior_denominator2.inverse();
      Eigen::VectorXd draw = sample_eigen(mean, covariance, z[g]);
      group_parameters_(Eigen::all, g) = draw;
      for (int i = 0; i < k; i++) write_double(mean(i));
      for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) write_double(covariance(i, j));
      for (int i = 0; i < k; i++) write_double(draw(i));
    }

    // SampleWorkingParameter
    {
      Eigen::MatrixXd posterior_denominator = working_parameter_covariance_.inverse();
      Eigen::VectorXd posterior_numerator = Eigen::VectorXd::Zero(k);
      Eigen::MatrixXd xi = group_parameters_;
      for (int g = 0; g < G; g++) {
        Eigen::MatrixXd X_group = X(members[g], Eigen::all);
        Eigen::VectorXd y_group = y(members[g], Eigen::all);
        Eigen::MatrixXd xi_group = xi(Eigen::all, g);
        posterior_denominator += ((xi_group).asDiagonal() * X_group.transpose() * X_group * (xi_group).asDiagonal()) / global_variance;
        posterior_numerator += (xi_group).asDiagonal() * X_group.transpose() * y_group / global_variance;
      }
      Eigen::VectorXd mean = posterior_denominator.inverse() * posterior_numerator;
      Eigen::MatrixXd posterior_denominator2 = working_parameter_covariance_.inverse();
      for (int g = 0; g < G; g++) {
        Eigen::MatrixXd X_group = X(members[g], Eigen::all);
        Eigen::MatrixXd xi_group = xi(Eigen::all, g);
        posterior_denominator2 += ((xi_group).asDiagonal() * X_group.transpose() * X_group * (xi_group).asDiagonal()) / (global_variance);
      }
      Eigen::MatrixXd covariance = posterior_denominator2.inverse();
      working_parameter_ = sample_eigen(mean, covariance, z[G]);
      for (int i = 0; i < k; i++) write_double(mean(i));
      for (int j = 0; j < k; j++) for (int i = 0; i < k; i++) write_double(covariance(i, j));
      for (int i = 0; i < k; i++) write_double(working_parameter_(i));
    }

    // VarianceComponentScale
    for (int component_id = 0; component_id < k; component_id++) {
      double output = variance_prior_scale_;
      for (int g = 0; g < G; g++) {
        output += group_parameters_(component_id, g) * group_parameters_(component_id, g);
      }
      write_double(output);
    }

    // SubtractNewPredictionFromResidual
    Eigen::MatrixXd alpha_diag = working_parameter_.asDiagonal().toDenseMatrix();
    Eigen::VectorXd new_prediction(n);
    for (int i = 0; i < n; i++) {
      double new_pred = X(i, Eigen::all) * alpha_diag * group_parameters_(Eigen::all, group[i]);
      y(i) = y(i) - new_pred;
      new_prediction(i) = new_pred;
    }
    for (int i = 0; i < n; i++) write_double(y(i));
    for (int i = 0; i < n; i++) write_double(new_prediction(i));

    // RandomEffectsTracker::ResetFromSample from the state just drawn
    for (int i = 0; i < n; i++) {
      double prev_pred = new_prediction(i);
      double new_pred = X(i, Eigen::all) * alpha_diag * group_parameters_(Eigen::all, group[i]);
      write_double(y(i) - new_pred + prev_pred);
    }

    // RandomEffectsContainer::Predict for the stored sample (beta = xi * alpha)
    for (int i = 0; i < n; i++) {
      double pred = 0;
      for (int j = 0; j < k; j++) {
        double beta = group_parameters_(j, group[i]) * working_parameter_(j);
        pred += X(i, j) * beta;
      }
      write_double(pred);
    }
  }
  return 0;
}
