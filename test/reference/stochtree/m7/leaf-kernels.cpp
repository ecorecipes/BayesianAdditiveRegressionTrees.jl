// Evaluate the multivariate leaf-regression kernels of StochTree 0.4.5 with
// the Eigen the engine vendors, for the P0 fixtures of milestone M7.
//
// The four expressions below are copied from StochTree, tag v0.4.5, commit
// 1c289728d3410b6c97f2991a9c8e3a4b6ae3325b (src/leaf_model.cpp,
// GaussianMultivariateRegressionLeafModel::NoSplitLogMarginalLikelihood,
// PosteriorParameterMean and PosteriorParameterVariance, and
// include/stochtree/normal_sampler.h, MultivariateNormalSampler::Sample),
// Copyright (c) 2023-2025 stochtree authors, MIT License. They are compiled
// here as the engine compiles them (build-m7-kernels.sh uses R's C++17
// compiler and flags with -ffp-contract=off), so that what they return is what
// the engine computes. This program is test tooling; nothing in the package
// is built from it.
//
// Input (stdin, little-endian): int32 count, then per case the doubles
// k, sigma2, Sigma_0 (k*k, column-major), XtWX (k*k), ytWX (k), z (k).
// Output (stdout): per case the doubles log_ml, mean (k), variance (k*k),
// sample (k).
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

int main() {
  int32_t count;
  if (std::fread(&count, sizeof(int32_t), 1, stdin) != 1) return 1;
  for (int32_t c = 0; c < count; c++) {
    int p = static_cast<int>(read_double());
    double global_variance = read_double();
    Eigen::MatrixXd Sigma_0_(p, p), XtWX(p, p), ytWX(1, p);
    for (int j = 0; j < p; j++) for (int i = 0; i < p; i++) Sigma_0_(i, j) = read_double();
    for (int j = 0; j < p; j++) for (int i = 0; i < p; i++) XtWX(i, j) = read_double();
    for (int i = 0; i < p; i++) ytWX(0, i) = read_double();
    Eigen::VectorXd std_norm_vec(p);
    for (int i = 0; i < p; i++) std_norm_vec(i) = read_double();

    // NoSplitLogMarginalLikelihood
    Eigen::MatrixXd I_p = Eigen::MatrixXd::Identity(p, p);
    double log_ml = (
      -0.5*std::log((I_p + (Sigma_0_ * XtWX)/global_variance).determinant()) + 0.5*((ytWX/global_variance) * (Sigma_0_.inverse() + (XtWX/global_variance)).inverse() * (ytWX/global_variance).transpose()).value()
    );
    // PosteriorParameterMean, PosteriorParameterVariance
    Eigen::VectorXd mean = (Sigma_0_.inverse() + (XtWX/global_variance)).inverse() * (ytWX/global_variance).transpose();
    Eigen::MatrixXd covariance = (Sigma_0_.inverse() + (XtWX/global_variance)).inverse();
    // MultivariateNormalSampler::Sample, with the standard normals given
    Eigen::LLT<Eigen::MatrixXd> decomposition(covariance);
    Eigen::MatrixXd covariance_chol = decomposition.matrixL();
    Eigen::VectorXd sampled_values_raw = mean + covariance_chol * std_norm_vec;

    write_double(log_ml);
    for (int i = 0; i < p; i++) write_double(mean(i));
    for (int j = 0; j < p; j++) for (int i = 0; i < p; i++) write_double(covariance(i, j));
    for (int i = 0; i < p; i++) write_double(sampled_values_raw(i));
  }
  return 0;
}
