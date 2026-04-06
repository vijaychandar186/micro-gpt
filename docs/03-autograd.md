# Autograd

`Value` is a scalar object that stores:

- `.data`: the forward value
- `.grad`: gradient of loss with respect to this node
- graph links to child nodes and local derivatives

When expressions are composed, `Value` records a computation graph. Calling `.backward()` performs reverse topological traversal and applies the chain rule to accumulate gradients.

This implements reverse-mode autodiff in a small, readable form.
