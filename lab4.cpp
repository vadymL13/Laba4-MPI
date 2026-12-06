#include <iostream>
#include <vector>
#include <random>
#include <cmath>
#include <mpi.h>
using namespace std;

double poly(double a, double b) {
    return 1.05 * a * a * a - 0.82 * a * a * b + 0.46 * a * b - 0.24 * b;
}

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = 0;
    if (rank == 0) {
        while (true) {
            cout << "Введіть N (1000..1000000): ";
            if (cin >> n && n >= 1000 && n <= 1000000) break;
            cin.clear();
            cin.ignore(10000, '\n');
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    vector<double> A, B;
    double seqSum = 0, seqTime = 0;
    if (rank == 0) {
        A.resize(n);
        B.resize(n);
        mt19937 gen(random_device{}());
        uniform_real_distribution<double> rnd(0, 5);
        for (int i = 0; i < n; i++) {
            A[i] = rnd(gen);
            B[i] = rnd(gen);
        }
        cout << "\nПерші елементи (i, A[i], B[i], C[i]):\n";
        for (int i = 0; i < 5; i++)
            cout << i << ": " << A[i] << "  " << B[i] << "  " << poly(A[i], B[i]) << "\n";
        volatile double zero = 0;
        double t = MPI_Wtime();
        for (int k = 0; k < 50; k++) {
            A[0] += zero;
            seqSum = 0;
            for (int i = 0; i < n; i++) seqSum += poly(A[i], B[i]);
        }
        seqTime = (MPI_Wtime() - t) / 50;
    }

    vector<int> cnt(size), shift(size);
    for (int r = 0, pos = 0; r < size; r++) {
        cnt[r] = n / size + (r < n % size ? 1 : 0);
        shift[r] = pos;
        pos += cnt[r];
    }
    vector<double> la(cnt[rank]), lb(cnt[rank]);

    // паралельна версія
    double parSum = 0;
    MPI_Barrier(MPI_COMM_WORLD);
    double t = MPI_Wtime();
    for (int k = 0; k < 50; k++) {
        MPI_Scatterv(A.data(), cnt.data(), shift.data(), MPI_DOUBLE, la.data(), cnt[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Scatterv(B.data(), cnt.data(), shift.data(), MPI_DOUBLE, lb.data(), cnt[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        double part = 0;
        for (int i = 0; i < cnt[rank]; i++) part += poly(la[i], lb[i]);
        MPI_Reduce(&part, &parSum, 1, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD);
    }
    double mine = (MPI_Wtime() - t) / 50, parTime = 0;
    MPI_Reduce(&mine, &parTime, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        cout << "\nN = " << n << ", процесів: " << size << "\n";
        cout << "Сума послідовно: " << seqSum << "\n";
        cout << "Сума паралельно: " << parSum << "\n";
        cout << (fabs(seqSum - parSum) < 1e-6 * fabs(seqSum) ? "Суми збігаються\n" : "Суми НЕ збігаються!\n");
        cout << "Час послідовно: " << seqTime * 1000 << " мс\n";
        cout << "Час паралельно: " << parTime * 1000 << " мс\n";
        cout << "Прискорення: " << seqTime / parTime << "\n";
    }

    MPI_Finalize();
    return 0;
}
