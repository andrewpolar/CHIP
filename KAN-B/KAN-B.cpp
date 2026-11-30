// KAN-B.cpp : This file contains the 'main' function. Program execution begins and ends there.
//

#include <iostream>
#include "UnitTest.h"
#include "Layer.h"

bool ValidateMedians(Layer* layer0, Layer* layer1, Layer* layer2, Layer* layer3,
	const std::vector<std::vector<int>>& features, const std::vector<std::vector<int>>& targets,
	double targetPearson, int epoch, long long ms) {

	int nRecords = (int)features.size();

	auto actual0 = std::vector<double>(nRecords);
	auto actual1 = std::vector<double>(nRecords);
	auto actual2 = std::vector<double>(nRecords);

	auto computed0 = std::vector<double>(nRecords);
	auto computed1 = std::vector<double>(nRecords);
	auto computed2 = std::vector<double>(nRecords);

	//validation
	for (int record = 0; record < nRecords; ++record) {
		layer0->PredictLayer(features[record], true);
		layer1->PredictLayer(layer0->response, true);
		layer2->PredictLayer(layer1->response, true);
		layer3->PredictTarget(layer2->response);

		actual0[record] = targets[record][0];
		actual1[record] = targets[record][1];
		actual2[record] = targets[record][2];

		computed0[record] = layer3->response[0];
		computed1[record] = layer3->response[1];
		computed2[record] = layer3->response[2];
	}
	double p1 = Pearson(computed0, actual0);
	double p2 = Pearson(computed1, actual1);
	double p3 = Pearson(computed2, actual2);

	if (epoch >= 0 && ms >= 0)
		printf("Pearsons for validation: %f %f %f, epoch %d, time in MS %lld\n", p1, p2, p3, epoch, ms);
	else
		printf("Pearsons for validation: %f %f %f\n", p1, p2, p3);

	if (p1 >= targetPearson && p2 >= targetPearson && p3 >= targetPearson)
		return true;
	else return false;
}

int main() {
	//data
	const int nTrainingRecords = 10'000;
	const int nValidationRecords = 2'000;
	const int nFeatures = 6;
	const int nTargets = 3;
	const double featureMin = 0.0;
	const double featureMax = 10.0;

	//network
	const int nU0 = 10;
	const int nU1 = 10;
	const int nU2 = 5;
	const int nU3 = nTargets;
	const int nPoints0 = 3;
	const int nPoints1 = 16;
	const int nPoints2 = 16;
	const int nPoints3 = 16;

	//training parameters
	const int alpha_shift = 5;
	const int nMaxEpochs = 32;
	const double termination = 0.985;

	std::random_device rd;
	std::mt19937 rng(rd());

	//data generation
	auto features_training = GenerateInputsMedians(nTrainingRecords, nFeatures, featureMin, featureMax, rng);
	auto features_validation = GenerateInputsMedians(nValidationRecords, nFeatures, featureMin, featureMax, rng);
	auto targets_training = ComputeTargetsMedians(features_training);
	auto targets_validation = ComputeTargetsMedians(features_validation);

	const int segment = 2048;

	const int new_feature_min = 0;
	const int new_feature_max = segment;

	const int new_target_min = 0;
	const int new_target_max = segment * (nPoints3 - 1);

	auto result = getColumnMinMax(features_training);
	auto new_features_training = renormalizeMatrix(features_training, result.first, result.second, new_feature_min, new_feature_max);

	result = getColumnMinMax(features_validation);
	auto new_features_validation = renormalizeMatrix(features_validation, result.first, result.second, new_feature_min, new_feature_max);

	result = getColumnMinMax(targets_training);
	auto new_targets_training = renormalizeMatrix(targets_training, result.first, result.second, new_target_min, new_target_max);

	result = getColumnMinMax(targets_validation);
	auto new_targets_validation = renormalizeMatrix(targets_validation, result.first, result.second, new_target_min, new_target_max);

	//data is ready, we start training
	auto tstart = std::chrono::high_resolution_clock::now();

	//objects
	auto layer0 = std::make_unique<Layer>(nU0, nFeatures, nPoints0, nPoints1, segment, rng, false);
	auto layer1 = std::make_unique<Layer>(nU1, nU0, nPoints1, nPoints2, segment, rng);
	auto layer2 = std::make_unique<Layer>(nU2, nU1, nPoints2, nPoints3, segment, rng);
	auto layer3 = std::make_unique<Layer>(nU3, nU2, nPoints3, nPoints3, segment, rng);

	printf("Targets are medians of random triangles, %d training records\n", nTrainingRecords);
	for (int epoch = 0; epoch < nMaxEpochs; ++epoch) {
		//training
		for (int record = 0; record < nTrainingRecords; ++record) {
			layer0->PredictLayer(new_features_training[record]);
			layer1->PredictLayer(layer0->response);
			layer2->PredictLayer(layer1->response);
			layer3->PredictTarget(layer2->response);

			for (int j = 0; j < nU3; ++j) {
				layer3->deltas[j] = (new_targets_training[record][j] - (int)layer3->response[j]) >> alpha_shift;
			}
			layer3->BackPropagation(layer3->deltas, layer2->deltas);
			layer2->BackPropagation(layer2->deltas, layer1->deltas);
			layer1->BackPropagation(layer1->deltas, layer0->deltas);

			layer3->Update();
			layer2->Update();
			layer1->Update();
			layer0->Update();
		}

		auto tend = std::chrono::high_resolution_clock::now();
		auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(tend - tstart);

		//validation
		bool status = ValidateMedians(layer0.get(), layer1.get(), layer2.get(), layer3.get(),
			new_features_validation, new_targets_validation, termination, epoch + 1, ms.count());

		if (status) break;
	}
}

