# Miniature AutoDiff Engine ala PyTorch

This project was a deep dive into the mechanics of autodiff engines, which powers modern deep learning frameworks like PyTorch and TensorFlow.

Big thank you to Gabriel Lucchesi and David Ulloa for teaching these concepts and mentoring this project!

## Key Concepts
* **Gradient Descent:** Optimization algorithm used to train models.
* **Backpropogation & The Chain Rule:** Algorithm for efficiently computing gradients by propogating them backward.
* **Topological Sort:** Method used to order the nodes in the graph to ensure gradients are computed in the correct order.

---

## How It Works
The `Tensor` object holds a scalar `data` value and a `grad` value. When two Tensors are combined in an operation (such as `c = a + b`), a new `Tensor` `c` is created that stores its `data` and also keeps track of its parent Tensors (`a` and `b`).
Each operation has a defined and local `_backward` function that applies the chain rule to propogate the gradient from the ouput Tensor back to its parents.
When `.backward()` is called on the final Tensor (the loss), it performs the following steps:
1. **Topological Sort:** It builds an ordered list of all Tensors in the graph.
2. **Backpropogation:** It iterates through the sorted list in reverse, calling the `_backward` function on each Tensor to compute and accumulate gradients for its parents.

---

## Work In Progress
Still implementing aa computational graph for visualizations.
