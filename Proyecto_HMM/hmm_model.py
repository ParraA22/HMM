"""Implementación de un Modelo Oculto de Markov usando Python y NumPy."""

import numpy as np


class HiddenMarkovModel:
    """Clase que representa un Modelo Oculto de Markov."""

    def __init__(
        self,
        hmm_states,
        hmm_observations,
        hmm_transition_prob,
        hmm_emission_prob,
        hmm_initial_prob,
    ):

        self.states = hmm_states
        self.observations = hmm_observations
        self.transition_prob = hmm_transition_prob
        self.emission_prob = hmm_emission_prob
        self.initial_prob = hmm_initial_prob

    def forward(self, observation_sequence):
        """Calcula la probabilidad de una secuencia usando el algoritmo Forward."""

        num_states = len(self.states)
        time_steps = len(observation_sequence)

        forward_matrix = np.zeros((time_steps, num_states))

        obs_index = {o: i for i, o in enumerate(self.observations)}

        first_obs_index = obs_index[observation_sequence[0]]

        # Inicialización
        for s in range(num_states):

            forward_matrix[0, s] = (
                self.initial_prob[s] * self.emission_prob[s][first_obs_index]
            )

        # Recursión
        for t in range(1, time_steps):

            obs_t = obs_index[observation_sequence[t]]

            for j in range(num_states):

                sum_prob = 0.0

                for i in range(num_states):

                    sum_prob += forward_matrix[t - 1, i] * self.transition_prob[i][j]

                forward_matrix[t, j] = sum_prob * self.emission_prob[j][obs_t]

        # Terminación
        total_probability = np.sum(forward_matrix[time_steps - 1])

        return total_probability


# -------------------------
# Datos del modelo
# -------------------------

states = ["Soleado", "Lluvioso"]

observations = ["Caminar", "Comprar", "Limpiar"]

transition_prob = np.array([[0.7, 0.3], [0.4, 0.6]])

emission_prob = np.array([[0.6, 0.3, 0.1], [0.1, 0.4, 0.5]])

initial_prob = np.array([0.6, 0.4])

# Crear modelo HMM
hmm = HiddenMarkovModel(
    states, observations, transition_prob, emission_prob, initial_prob
)
