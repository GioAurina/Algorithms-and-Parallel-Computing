#include "matrix_diff.hpp"

la::dense_matrix la::vertical_diff(const la::dense_matrix& A){
    la::dense_matrix r(A.rows() - 1, A.columns());
    for(size_t i = 0; i < A.rows() - 1; ++i){
        for(size_t j = 0; j < A.columns(); ++j){
            r(i, j) = A(i+1, j) - A(i, j);
        }
    }
    return r;
}