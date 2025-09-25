import numpy as np

def bisection_method(f, interval, tol, max_iter=1000):
    a = interval[0]
    b = interval[1]
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        quit()
    n = 0
    while(b - a) / 2 > tol and n < max_iter:
        c = (a + b) / 2
        if f(c) == 0:
            return [c, n]
        if f(a)*f(c) < 0:
            b = c
            fb = f(c)
        else:
            a = c
            fa = f(c)
        n += 1
    return (a+b)/2, n

def fpi(x0, g, tol, max_iter=1000):
    x_old = x0
    for n in range(1, max_iter + 1):
        x_new = g(x_old) 
        if abs(x_new - x_old) < tol:
            return x_new, n
        x_old = x_new
    return x_old, max_iter

def newton_method(x0, f, df, tol, max_iter=1000):
    x_old = x0
    for n in range(1, max_iter + 1):
        x_new = x_old - f(x_old)/df(x_old)
        if abs(x_new - x_old) < tol:
            return x_new, n
        x_old = x_new
    return x_old, max_iter

f = lambda x: np.cos(x)
df = lambda x: -np.sin(x)
g1 = lambda x: x + np.cos(x)
g2 = lambda x: x + np.cos(x) * -1

tol = 1e-5

positive_root1 = np.pi / 2
positive_root2 = 3 * np.pi / 2

bis1, bis1_n = bisection_method(f, [1, 2], tol) 
bis2, bis2_n = bisection_method(f, [4, 5], tol) 

fpi1, fpi1_n = fpi(2.0, g1, tol) 
fpi2, fpi2_n = fpi(5.0, g2, tol)  

newt1, newt1_n = newton_method(2.0, f, df, tol) 
newt2, newt2_n = newton_method(5.0, f, df, tol) 

print("\nBisection method:")
print(f" First Root = {bis1} (iterations: {bis1_n}, error: {abs(bis1 - positive_root1)})")
print(f" Second Root = {bis2} (iterations: {bis2_n}, error: {abs(bis2 - positive_root2)})")

print("\nFixed-Point Iteration:")
print(f" First Root = {fpi1} (iterations: {fpi1_n}, error: {abs(fpi1 - positive_root1)})")
print(f" Second Root = {fpi2} (iterations: {fpi2_n}, error: {abs(fpi2 - positive_root2)})")

print("\nNewton's Method:")
print(f" First Root = {newt1} (iterations: {newt1_n}, error: {abs(newt1 - positive_root1)})")
print(f" Second Root = {newt2} (iterations: {newt2_n}, error: {abs(newt2 - positive_root2)})")