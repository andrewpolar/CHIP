#pragma once
#include <iostream>
#include <iomanip>
#include <vector>
#include <random>
#include <cassert>
#include <chrono>
#include <thread>

double Pearson(const std::vector<double>& x, const std::vector<double>& y) {
	int len = (int)x.size();
	double xmean = 0.0;
	double ymean = 0.0;
	for (int i = 0; i < len; ++i) {
		xmean += x[i];
		ymean += y[i];
	}
	xmean /= len;
	ymean /= len;

	double covariance = 0.0;
	for (int i = 0; i < len; ++i) {
		covariance += (x[i] - xmean) * (y[i] - ymean);
	}

	double stdX = 0.0;
	double stdY = 0.0;
	for (int i = 0; i < len; ++i) {
		stdX += (x[i] - xmean) * (x[i] - xmean);
		stdY += (y[i] - ymean) * (y[i] - ymean);
	}
	stdX = sqrt(stdX);
	stdY = sqrt(stdY);
	return covariance / stdX / stdY;
}

double Pearson(const std::vector<int>& x, const std::vector<int>& y) {
	int len = (int)x.size();
	double xmean = 0.0;
	double ymean = 0.0;
	for (int i = 0; i < len; ++i) {
		xmean += x[i];
		ymean += y[i];
	}
	xmean /= len;
	ymean /= len;

	double covariance = 0.0;
	for (int i = 0; i < len; ++i) {
		covariance += (x[i] - xmean) * (y[i] - ymean);
	}

	double stdX = 0.0;
	double stdY = 0.0;
	for (int i = 0; i < len; ++i) {
		stdX += (x[i] - xmean) * (x[i] - xmean);
		stdY += (y[i] - ymean) * (y[i] - ymean);
	}
	stdX = sqrt(stdX);
	stdY = sqrt(stdY);
	return covariance / stdX / stdY;
}

///////// Medians
double Median1(double x1, double y1, double x2, double y2, double x3, double y3) {
	double t1 = x1 - (x2 + x3) / 2.0;
	double t2 = y1 - (y2 + y3) / 2.0;
	t1 *= t1;
	t2 *= t2;
	return sqrt(t1 + t2);
}
double Median2(double x1, double y1, double x2, double y2, double x3, double y3) {
	double t1 = x2 - (x1 + x3) / 2.0;
	double t2 = y2 - (y1 + y3) / 2.0;
	t1 *= t1;
	t2 *= t2;
	return sqrt(t1 + t2);
}
double Median3(double x1, double y1, double x2, double y2, double x3, double y3) {
	double t1 = x3 - (x2 + x1) / 2.0;
	double t2 = y3 - (y2 + y1) / 2.0;
	t1 *= t1;
	t2 *= t2;
	return sqrt(t1 + t2);
}
std::vector<std::vector<double>> GenerateInputsMedians(int nRecords, int nFeatures, double min, double max, std::mt19937& RND) {
	std::uniform_real_distribution<double> dist(min, max);
	std::vector<std::vector<double>> x(nRecords);
	for (int i = 0; i < nRecords; ++i) {
		x[i] = std::vector<double>(nFeatures);
		for (int j = 0; j < nFeatures; ++j) {
			x[i][j] = dist(RND);
		}
	}
	return x;
}
std::vector<std::vector<double>> ComputeTargetsMedians(const std::vector<std::vector<double>>& x) {
	size_t nRecords = (int)x.size();
	std::vector<std::vector<double>> y(nRecords);
	for (size_t i = 0; i < nRecords; ++i) {
		y[i] = std::vector<double>(3);
		for (int j = 0; j < 3; ++j) {
			y[i][0] = Median1(x[i][0], x[i][1], x[i][2], x[i][3], x[i][4], x[i][5]);
			y[i][1] = Median2(x[i][0], x[i][1], x[i][2], x[i][3], x[i][4], x[i][5]);
			y[i][2] = Median3(x[i][0], x[i][1], x[i][2], x[i][3], x[i][4], x[i][5]);
		}
	}
	return y;
}
///////// End medians

std::pair<std::vector<double>, std::vector<double>> getColumnMinMax(const std::vector<std::vector<double>>& matrix) {
	if (matrix.empty() || matrix[0].empty())
		return {};

	const size_t cols = matrix[0].size();
	std::vector<double> mins = matrix[0];
	std::vector<double> maxs = matrix[0];
	for (const auto& row : matrix) {
		for (size_t j = 0; j < cols; ++j){
			mins[j] = std::min(mins[j], row[j]);
			maxs[j] = std::max(maxs[j], row[j]);
		}
	}
	return { mins, maxs };
}

//std::vector<std::vector<double>> renormalizeMatrix(const std::vector<std::vector<double>>& matrix,
//	const std::vector<double>& mins, const std::vector<double>& maxs, double newMin, double newMax) {
//	if (matrix.empty() || matrix[0].empty())
//		return {};
//
//	const size_t cols = matrix[0].size();
//	std::vector<std::vector<double>> result(matrix.size(), std::vector<double>(cols));
//	for (size_t j = 0; j < cols; ++j) {
//		double range = maxs[j] - mins[j];
//		for (size_t i = 0; i < matrix.size(); ++i) {
//			if (range == 0.0) {
//				result[i][j] = newMin;
//			}
//			else {
//				double normalized = newMin + (matrix[i][j] - mins[j]) * (newMax - newMin) / range;
//				result[i][j] = std::round(normalized);
//			}
//		}
//	}
//	return result;
//}

std::vector<std::vector<int>> renormalizeMatrix(const std::vector<std::vector<double>>& matrix,
	const std::vector<double>& mins, const std::vector<double>& maxs, int newMin, int newMax) {
	if (matrix.empty() || matrix[0].empty())
		return {};

	const size_t cols = matrix[0].size();
	std::vector<std::vector<int>> result(matrix.size(), std::vector<int>(cols));
	for (size_t j = 0; j < cols; ++j) {
		double range = maxs[j] - mins[j];
		for (size_t i = 0; i < matrix.size(); ++i) {
			if (range == 0.0) {
				result[i][j] = newMin;
			}
			else {
				double normalized = newMin + (matrix[i][j] - mins[j]) * (newMax - newMin) / range;
				result[i][j] = (int)std::round(normalized);
				if (result[i][j] < newMin) result[i][j] = newMin;
				if (result[i][j] > newMax) result[i][j] = newMax;
			}
		}
	}
	return result;
}

void ShowMatrix(const std::vector<std::vector<int>>& matrix) {
	size_t rows = matrix.size();
	size_t cols = matrix[0].size();
	for (size_t i = 0; i < rows; ++i) {
		for (size_t j = 0; j < cols; ++j) {
			printf("%d ", matrix[i][j]);
		}
		printf("\n");
	}
}

void ShowMatrix(const std::vector<std::vector<double>>& matrix) {
	size_t rows = matrix.size();
	size_t cols = matrix[0].size();
	for (size_t i = 0; i < rows; ++i) {
		for (size_t j = 0; j < cols; ++j) {
			printf("%4.1f  ", matrix[i][j]);
		}
		printf("\n");
	}
}
