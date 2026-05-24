"""Aplicación Flask para el Modelo Oculto de Markov."""

from flask import Flask, render_template, request

import numpy as np

from hmm_model import HiddenMarkovModel

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    """Ruta principal."""

    probability = None

    sequence = []

    if request.method == "POST":

        user_input = request.form.get("sequence")

        sequence = [item.strip() for item in user_input.split(",")]

        # Observaciones dinámicas
        observations = sequence

        # Estados ocultos
        states = ["Soleado", "Lluvioso"]

        # Probabilidades de transición
        transition_prob = np.array([[0.7, 0.3], [0.4, 0.6]])

        # Probabilidades de emisión dinámicas
        num_obs = len(observations)

        emission_prob = np.random.rand(len(states), num_obs)

        # Normalizar probabilidades
        emission_prob = emission_prob / emission_prob.sum(axis=1, keepdims=True)

        # Probabilidades iniciales
        initial_prob = np.array([0.6, 0.4])

        # Crear modelo dinámico
        hmm = HiddenMarkovModel(
            states, observations, transition_prob, emission_prob, initial_prob
        )

        # Calcular probabilidad
        probability = round(hmm.forward(sequence), 6)

    return render_template("index.html", probability=probability, sequence=sequence)


if __name__ == "__main__":
    app.run(debug=True)
