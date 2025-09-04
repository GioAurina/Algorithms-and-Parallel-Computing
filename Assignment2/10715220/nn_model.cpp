//
// Created by Danilo Ardagna on 01/11/23.
//

#include "nn_model.h"

la::dense_matrix nn_model::predict(const la::dense_matrix &input_vector) const {
    la::dense_matrix new_vect = input_vector;
    for(layer const &l : layers) {
        la::dense_matrix output_vector = l.eval(new_vect);
        swap (output_vector, new_vect);
    }
    return new_vect;
}

void nn_model::add_layer(const layer & l) {
    layers.push_back(l);
}
