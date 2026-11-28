# CSCI-SHU 375 Reinforcement Learning: Final Project Instructions

The goal of the final project is to practice by yourself an algorithm from the reinforcement learning literature (see the list of papers at the end). You are to work in groups of **3 or 4 students**. There will be **one submission per group**.

## 1. Deliveries

The deliveries will include:

- **The final paper presenting your project:** it should include at least the following sections:
  - **An introduction**
  - **A description of the environment** (with description of the problem and its MDP formulation)
  - **A description of the algorithm** (with pseudo-code): you should study and implement at least one algorithm
  - **A section about experimental results** (including the interpretation of the results):
    - Some of the numerical experiments should illustrate the performance of the algorithms.
    - Some experiments should also highlight the limitations of the algorithm (e.g., cases where the algorithm fails, under some circumstances).
  - **A conclusion**
- **The video of the presentation (or in-person presentation):** 10 minutes; each member of the team should participate in the presentation; all the important aspects of your project should be discussed.
- **The slides of your presentation**
- **The source code:** it should be well structured and well commented (in particular, every class and every function should be documented using a standard documentation style of your choice).

## 2. Evaluation

Projects will be graded according to the following 5 aspects:

- **Environment:** choice justification, definition, ...
- **Algorithm:** choice justification, understanding of how it works, ...
- **Results:** general performance but also interpretation, limitations of the algorithm, ...
- **Presentation and paper:** clarity, completeness, ...
- **Code:** clarity, completeness, ...

There will be **extra-credit** for extra efforts (e.g., comparison of various models/algorithms, ...) and creativity (e.g., extra sophistication, ...).

Notice that the performance of the algorithm is just one criterion among many. It is important to show that you understand what you are doing. Whether you are satisfied or not with your results, please explain why. Including explanations about what worked as well as what did not work is interesting.

## 3. List of Papers

Choose one paper among the following and either select one of the examples studied in it or propose a new example (you will need to justify your choice):

### Tabular RL

1. Watkins, C. J. C. H. (1989). Learning from delayed rewards. (Chapter 11)
2. Hasselt, H. (2010). Double Q-learning. Advances in neural information processing systems, 23.
3. Hu, J., & Wellman, M. P. (2003). Nash Q-learning for general-sum stochastic games. Journal of machine learning research, 4(Nov), 1039-1069.

### Deep RL

4. Van Hasselt, H., Guez, A., & Silver, D. (2016). Deep reinforcement learning with double Q-learning. In Proceedings of the AAAI conference on artificial intelligence (Vol. 30, No. 1).
5. Lillicrap, T.P., Hunt, J.J., Pritzel, A., Heess, N., Erez, T., Tassa, Y., Silver, D. and Wierstrass, D. (2015). Continuous control with deep reinforcement learning. arXiv preprint arXiv:1509.02971.
6. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.

### Applications of RL to Generative AI

7. Black, K., Janner, M., Du, Y., Kostrikov, I., & Levine, S. (2024). Training Diffusion Models with Reinforcement Learning. In The Twelfth International Conference on Learning Representations.
8. Guo, D., Yang, D., Zhang, H., Song, J., Zhang, R., Xu, R., ... & He, Y. (2025). Deepseek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv preprint arXiv:2501.12948.
