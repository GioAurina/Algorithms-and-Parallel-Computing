//
// Created by Roberto Sala on 12/09/23.
//

#include "Adam.h"
#include <random>
#include <cmath>


std::vector<int> Adam::create_batch() {

    std::vector<int> indices;

    for (std::size_t i = 0; i < dim_batch; ++i)
        indices.push_back(distribution(generator));

    return indices;

}


double Adam::evaluate_batch(const Point &parameters, const std::vector<int> & batch) const {

    double value = 0.0;

    for (const auto i : batch)
        value += f.evaluate(observations[i], parameters);

    return value / batch.size();

}


double Adam::evaluate_partial_derivative_batch(std::size_t j, const Point &parameters, const std::vector<int> & batch) const {

    double value = 0.0;

    for(const auto i : batch) {
        value += f.evaluate_partial_derivative(j, observations[i], parameters);
    }

    return value / batch.size();

}


void Adam::set_f(const FunctionRn &f_) {

    f = f_;

}


void Adam::set_observations(const std::vector<Point> &observations_) {

    observations = observations_;

}


void Adam::set_dim_batch(unsigned int dim_batch_) {

    dim_batch = dim_batch_;

}


void Adam::set_tolerance(double tolerance_) {

    tolerance = tolerance_;

}


void Adam::set_max_iterations(unsigned int max_iterations_) {

    max_iterations = max_iterations_;

}


void Adam::set_inf_limits(const std::vector<double> &inf_limits_) {

    inf_limits = inf_limits_;

}


void Adam::set_sup_limits(const std::vector<double> &sup_limits_) {

    sup_limits = sup_limits_;

}


const FunctionRn & Adam::get_f() const {

    return f;

}


const std::vector<Point> & Adam::get_observations() const {

    return observations;

}


unsigned int Adam::get_dim_batch() const {

    return dim_batch;

}


double Adam::get_tolerance() const {

    return tolerance;

}


unsigned int Adam::get_max_iterations() const {

    return max_iterations;

}


const std::vector<double> & Adam::get_inf_limits() const {

    return inf_limits;

}


const std::vector<double> & Adam::get_sup_limits() const {

    return sup_limits;

}


Point Adam::solve(const Point &initial_parameters) {
    unsigned int t = 0;
    unsigned int n = initial_parameters.get_dimension();
    std::vector<double> m (n);
    std::vector<double> m_hat (n);
    std::vector<double> v (n);
    std::vector<double> v_hat (n);
    std::vector<double> g (n);
    std::vector<int> group;
    Point new_parameters;
    Point old_parameters;
    new_parameters.set_coordinates(initial_parameters.get_coordinates());
    double dist = 0;
    double evaluation = 0;
    bool stop = false;
    while(!stop){
        group = create_batch ();
        ++t;
        old_parameters.set_coordinates(new_parameters.get_coordinates());
        for(std::size_t j = 0; j < (old_parameters.get_dimension ()); ++j){
            g[j] = evaluate_partial_derivative_batch (j, old_parameters, group);
            m[j] = gamma1 * m[j] + (1-gamma1) * g[j];
            v[j] = gamma2 * v[j] + (1-gamma2) * g[j] * g[j];
            m_hat[j] = m[j] / (1-pow(gamma1, t));
            v_hat[j] = v[j] / (1-pow(gamma2, t));
            new_parameters.set_coordinate (j, old_parameters.get_coordinate(j) - (alpha*m_hat[j]) / (sqrt(v_hat[j])+epsilon));
            if(new_parameters.get_coordinate (j) > sup_limits[j])
                new_parameters.set_coordinate(j, sup_limits[j]);
            if(new_parameters.get_coordinate (j) < inf_limits[j])
                new_parameters.set_coordinate(j, inf_limits[j]);
        }
        dist = new_parameters.distance(old_parameters);
        evaluation = fabs(evaluate_batch(new_parameters, group) - evaluate_batch(old_parameters, group));
        stop = t>=max_iterations || dist<epsilon || evaluation<tolerance;
    }

    std::cout << "Number of iterations: " << t << std::endl;
    std::cout << "Distance: " << dist << std::endl;
    std::cout << "Difference between evaluations of f: " << evaluation << std::endl;
    return new_parameters;
}

