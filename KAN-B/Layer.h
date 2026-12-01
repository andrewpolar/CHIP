#pragma once
#include <iostream>
#include <random>
#include <cassert>
#include <vector>
#include <cstddef>

class Layer {
public:
    Layer(int nUrysohns, int nFunctionsInU, int nPointsInArg, int nPointsInFunc, int segment, 
        std::mt19937& RND, bool useDerivatives = true) :
        response(nUrysohns),
        deltas(nUrysohns),
        derivatives(useDerivatives ? nUrysohns * nFunctionsInU : 0),
        useDerivatives(useDerivatives),
        matrix(nUrysohns * nFunctionsInU * nPointsInArg),
        indexes(nUrysohns * nFunctionsInU),
        offsets(nUrysohns * nFunctionsInU),
        nUrysohns(nUrysohns),
        nFunctionsInU(nFunctionsInU),
        nPointsInArg(nPointsInArg),
        fixedMin(0), 
        fixedMax((nPointsInFunc - 1) * segment),
        segment(segment) {

        assert(nUrysohns > 0);
        assert(nFunctionsInU > 0);
        assert(nPointsInArg >= 2);

        InitializeLayer(nPointsInFunc, RND);
    }

    void PredictLayer(const std::vector<int>& input, bool freezeModel = false) {
        assert(static_cast<int>(input.size()) == nFunctionsInU);

        for (int k = 0; k < nUrysohns; ++k) {
            int x = 0;
            int off = k * nFunctionsInU;

            for (int j = 0; j < nFunctionsInU; ++j) {
                x += Compute(input[j], off + j);
            }
            if (nFunctionsInU >= 1 && nFunctionsInU <= 50) {
                x = (x * numerator[nFunctionsInU - 1]) >> 12;
            }
            else {
                printf("The number of functions exceeds the lookup table range (1-50).\n");
                exit(EXIT_FAILURE);
            }

            if (freezeModel) {
                response[k] = x;
                if (response[k] < fixedMin) response[k] = fixedMin;
                if (response[k] > fixedMax) response[k] = fixedMax;
            }
            else {
                if (x > fixedMax) {
                    int delta = fixedMax - x;
                    for (int j = 0; j < nFunctionsInU; ++j) {
                        Update(delta + (delta >> 1), off + j);
                    }
                    x = fixedMax;
                }
                else if (x < fixedMin) {
                    int delta = fixedMin - x;
                    for (int j = 0; j < nFunctionsInU; ++j) {
                        Update(delta + (delta >> 1), off + j);
                    }
                    x = fixedMin;
                }
                response[k] = x; 
            }
        }
    }

    void PredictTarget(const std::vector<int>& input) {
        assert(static_cast<int>(input.size()) == nFunctionsInU);

        for (int k = 0; k < nUrysohns; ++k) {
            int x = 0;
            int off = k * nFunctionsInU;
            for (int j = 0; j < nFunctionsInU; ++j) {
                x += Compute(input[j], off + j);
            } 
            if (nFunctionsInU >= 1 && nFunctionsInU <= 50) {
                x = (x * numerator[nFunctionsInU - 1]) >> 12;
            }
            else {
                printf("The number of functions exceeds the lookup table range (1-50).\n");
                exit(EXIT_FAILURE);
            }
            response[k] = x;
        }
    }

    void BackPropagation(const std::vector<int>& deltasIn, std::vector<int>& deltasOut) {
        assert(useDerivatives &&
            "BackPropagation called on layer without derivatives");

        if (!useDerivatives)
            return;

        assert(static_cast<int>(deltasIn.size()) == nUrysohns);
        assert(static_cast<int>(deltasOut.size()) == nFunctionsInU);

        // Compute derivatives of the active univariate functions.
        for (int k = 0; k < nUrysohns; ++k) {
            for (int j = 0; j < nFunctionsInU; ++j) {
                int id = k * nFunctionsInU + j;
                int position = id * nPointsInArg + indexes[id];
                derivatives[j * nUrysohns + k] = (matrix[position + 1] - matrix[position]) >> deltaShift;
            }
        }

        // Accumulate derivative contributions and average them.
        for (int j = 0; j < nFunctionsInU; ++j) {
            int sum = 0;
            for (int k = 0; k < nUrysohns; ++k) {
                sum += derivatives[j * nUrysohns + k] * deltasIn[k];
            }
            if (nUrysohns >= 1 && nUrysohns <= 50) {
                sum = (sum * numerator[nUrysohns - 1]) >> 12;
            }
            else {
                printf("The number of Urysohns exceeds the lookup table range (1-50).\n");
                exit(EXIT_FAILURE);
            }
            deltasOut[j] = sum;
        }
    }

    void Update() {
        for (int k = 0; k < nUrysohns; ++k) {
            int off = k * nFunctionsInU;
            for (int j = 0; j < nFunctionsInU; ++j) {
                Update((int)deltas[k], off + j);
            }
        }
    }

    int GetLayerSize() {
        return (int)matrix.size();
    }

    std::vector<int> response;
    std::vector<int> deltas;

private:
    std::vector<int> matrix;
    std::vector<int> derivatives;
    std::vector<int> indexes;
    std::vector<int> offsets;
    int nUrysohns, nFunctionsInU, nPointsInArg;
    int fixedMin, fixedMax, segment, deltaShift;
    bool useDerivatives;

    void InitializeLayer(int nPointsInFunc, std::mt19937& RND) {
        int fmean = ((nPointsInFunc - 1) * segment) >> 1;
        int frange4 = fmean >> 1;
        int low = (fmean - frange4);
        int high = (fmean + frange4);

        deltaShift = 0;
        int s = segment;
        while (s > 1) {
            s >>= 1;
            ++deltaShift;
        }

        std::uniform_int_distribution<int> dist(low, high);
        for (int id = 0; id < nUrysohns * nFunctionsInU; ++id) {
            indexes[id] = 0;
            offsets[id] = 0;
            int base = id * nPointsInArg;
            for (int p = 0; p < nPointsInArg; ++p) {
                matrix[base + p] = dist(RND);
            }
        }
    }

    inline int Compute(int x, int id) {
        int index = x >> deltaShift;
        int offset = x & (segment - 1);
        if (index < 0) {
            index = 0;
            offset = 1;
        }
        if (index > nPointsInArg - 2) {
            index = nPointsInArg - 2;
            offset = segment - 1;
        }
        indexes[id] = index;
        offsets[id] = offset;

        int base = id * nPointsInArg;
        int f0 = matrix[base + index];
        int f1 = matrix[base + index + 1];
        return f0 + (((f1 - f0) * offset) >> deltaShift);
    }

    inline void Update(int delta, int id) {
        int base = id * nPointsInArg;
        int index = indexes[id];
        int offset = offsets[id];
        int tmp = delta * offset >> deltaShift;
        matrix[base + index + 1] += tmp;
        matrix[base + index] += delta - tmp;
    }

    //this is lookup table to avoid division by integer
    //the number in array is numerator corresponding to 
    //binary shift by 12 bits, for example
    //N/7 = N * numerator[7-1] >> 12.
    const int numerator[50] = {
        4096, 2048, 1365, 1024, 819,
        683, 585, 512, 455, 410,
        372, 341, 315, 293, 273,
        256, 241, 228, 216, 205,
        195, 186, 178, 171, 164,
        158, 152, 146, 141, 137,
        132, 128, 124, 120, 117,
        114, 111, 108, 105, 102,
        100, 98, 95, 93, 91,
        89, 87, 85, 84, 82
    };
};

