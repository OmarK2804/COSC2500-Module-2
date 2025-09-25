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

f = lambda x: (x-1)**3 * (x+2)
df = lambda x: 4*x**3 - 3*x**2 - 6*x + 5
g1 = lambda x: x + ((x-1)**3 * (x+2)) * 0.037
g2 = lambda x: x + ((x-1)**3 * (x+2)) * -0.037

tol = 1e-5

root1 = -2
root2 = 1

bis1, bis1_n = bisection_method(f, [-3, -1], tol) 
bis2, bis2_n = bisection_method(f, [0, 2], tol) 

fpi1, fpi1_n = fpi(-2, g1, tol)
fpi2, fpi2_n = fpi(1, g2, tol)  

newt1, newt1_n = newton_method(-3, f, df, tol) 
newt2, newt2_n = newton_method(0, f, df, tol) 

print("\nBisection method:")
print(f" Root 1 = {bis1} (iterations: {bis1_n}, error: {abs(bis1 - root1)})")
print(f" Root 2 = {bis2} (iterations: {bis2_n}, error: {abs(bis2 - root2)})")

print("\nFixed-Point Iteration:")
print(f" Root 1 = {fpi1} (iterations: {fpi1_n}, error: {abs(fpi1 - root1)})")
print(f" Root 2 = {fpi2} (iterations: {fpi2_n}, error: {abs(fpi2 - root2)})")

print("\nNewton's Method:")
print(f" Root 1 = {newt1} (iterations: {newt1_n}, error: {abs(newt1 - root1)})")
print(f" Root 2 = {newt2} (iterations: {newt2_n}, error: {abs(newt2 - root2)})")