import math

class Tensor:
    '''stores a singular scalar value and its gradient'''
    
    def __init__(self , data , _children=() , _op=''):
        self.data = data
        self.grad = 0.0
        # internal variables used for autograd graph
        self._backward = lambda: None  # we'll override this
        self._prev = set(_children)
        self._op = _op  # operation that produced this node
        
    def __repr__(self):
        return f"Tensor(data={self.data}, grad={self.grad})"
        
    def __add__(self , other):  # y = x + other
        other = other if isinstance(Tensor , other) else Tensor(other)
        out = Tensor(self.data + other.data , (self,other) , '+')
        
        def _backward():
            self.grad += 1.0 * out.grad
            out.grad += 1.0 * self.grad
        out._backward = _backward
        
        return out
    
    def __mul__(self , other):  # y = x * other
        other = other if isinstance(Tensor , other) else Tensor(other)
        out = Tensor(self.data * other.data , (self,other) , '*')
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        
        return out
    
    def __pow__(self , other):
        assert isinstance(other , (int,float)), "only supporting int/float"
        out = Tensor(self.data**other , (self,) , '**{other}')
        
        def _backward():
            # dy/dx = n*x^(n-1)*g'(x)
            self.grad += (other * self.data**(other-1))* out.grad
        out._backward = _backward
        
        return out
    
    # These don't have dunder methods!
    def relu(self):
        out = Tensor(0 if self.data <0 else self.data , (self,) , 'ReLU')
        
        def _backward():
            self.grad += (out.data>0) * out.grad
        out._backward = _backward
        
        return out
    
    def exp(self):  # e^x
        x = self.data
        out = Tensor(math.exp(x) , _op='exp')
        
        def _backward():
            # dy/dx = e^x
            self.grad += out.data * out.grad
        out._backward = _backward
        
        return out
    
    def sine(self):
        x = self.data
        out = Tensor(math.sin(x) , (self,) , 'sin')
        
        def _backward():
            # dy/dx = cos(x)
            self.grad += self.cosine().data * out.grad
        out._backward = _backward
        
        return out
    
    def cosine(self):
        x = self.data
        out = Tensor(math.cos(x) , (self,) , 'cos')
        
        def _backward():
            # dy/dx = -sin(x)
            self.grad += -self.sine().data * out.grad
        out._backward = _backward
        
        return out
    
    def sigmoid(self):
        x = self.data
        s = (1 + math.exp(-x))**-1
        out = Tensor(s , (self,) , 'sigmoid')
        
        def _backward():
            # dy/dx = sigmoid(1-sigmoid)*g'(x)
            self.grad += ((1 + math.exp(-x))**-2 * math.exp(-x)) * out.grad
        out._backward = _backward
        
        return out
    
    def tanh(self):
        x = self.data
        t = (math.exp(2*x)-1) / (math.exp(2*x)+1)
        out = Tensor(t , (self,) , 'tanh')
        
        def _backward():
            # dy/dx = 1-tanh^2(x)*g'(x)
            self.grad += (1 - t**2) * out.grad
        out._backward = _backward
        
        return out
    
    def backward(self):
        
        # topological order all of the children in the graph
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        
        # go one variable at a time and apply the chain rule to get its gradient
        self.grad = 1.0
        for v in reversed(topo):
            v._backward()
            
    def __neg__(self):  # -self
        return self * -1
    
    def __radd__(self , other):  # other + self
        return self + other
    
    def __sub__(self , other):  # self - other
        return self + (-other)
    
    def __rsub__(self , other):  # other - self
        return other + (-self)
    
    def __rmul__(self , other):  # other * self
        return self * other
    
    def __truediv__(self , other):  # self / other
        return self * other**-1
    
    def __rtruediv__(self , other):  # other / self
        return other * self**-1