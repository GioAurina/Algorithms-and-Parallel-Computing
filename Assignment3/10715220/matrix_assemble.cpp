#include "matrix_assemble.hpp"

la::dense_matrix la::assemble_cols(const la::dense_matrix& local_A){
    int size;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    unsigned local_r = local_A.columns();
    unsigned local_c = local_A.rows();
    la::dense_matrix t(local_r, local_c);
    t = local_A.transposed();
    unsigned new_r = local_r * size;
    unsigned new_c = local_c;
    la::dense_matrix A(new_r, new_c);
    MPI_Allgather(t.data(), local_r * new_c, MPI_DOUBLE, A.data(), local_r * new_c, MPI_DOUBLE, MPI_COMM_WORLD);
    return A.transposed();
}