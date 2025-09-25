import numpy as np

def gss(f, a, b, tol, max_iter=100):
	g=(np.sqrt(5)-1)/2
	
	x1 = a+(1-g)*(b-a)
	x2 = a+g*(b-a)
	f1=f(x1)
	f2=f(x2)
	
	n = 0
	
	for _ in range(max_iter):
		n += 1
		if abs(b - a) < tol:
			break
		
		if f1 < f2:				
			b=x2
			x2=x1
			f2=f1
			x1=a+(1-g)*(b-a)
			f1=f(x1)	
		else:						
			a=x1 
			x1=x2 
			x2=a+g*(b-a)
			f1=f2 
			f2=f(x2)
	return (a+b)/2, n

def spi(f, r, s, t, tol, max_iter=100):
    x = [r, s, t]
    fr = f(r)
    fs = f(s)
    ft = f(t)
    n = 0
    for _ in range(max_iter):
        n += 1
        if abs(t-s) < tol:
            break

        denom = 2 * ((s - r) * (ft - fs) - (fs - fr) * (t - s))
        if abs(denom) < 1e-12:
            break

        x_new = ((r + s) / 2) - ((fs - fr) * (t - r) * (t - s)) / denom
        x.append(x_new)

        t = s
        s = r
        r = x[-1]
        ft = fs
        fs = fr
        fr = f(r)
    return x, n

def newton_method(f, df, ddf, x0, tol, max_iter=100):
    x = x0
    n = 0

    for _ in range(max_iter):
        n += 1

        if abs(df(x)) < tol:
            break
            
        if abs(ddf(x)) < 1e-12:
            break
            
        x_new = x - df(x) / ddf(x)
        
        if abs(x_new - x) < tol:
            break
            
        x = x_new

    return x, f(x), n

def f(x):
    return (x - 7/11)**2 * (x + 3/13) * np.exp(-x**2)

def df(x):
    # Let u = (x - 7/11)^2, v = (x + 3/13), w = exp(-x^2)
    # f'(x) = u'vw + uv'w + uvw'
    
    u = (x - 7/11)**2
    v = (x + 3/13)
    w = np.exp(-x**2)
    
    u_prime = 2 * (x - 7/11)
    v_prime = 1
    w_prime = -2 * x * np.exp(-x**2)
    
    return u_prime * v * w + u * v_prime * w + u * v * w_prime

def ddf(x):
    h = 1e-6
    cd = (df(x + h) - df(x - h)) / (2 * h)

    return cd
    
def find_critical_points(func, func_prime, domain=(-3, 3), n_points=10000):
    """Find all critical points by detecting sign changes in the derivative"""
    x_vals = np.linspace(domain[0], domain[1], n_points)
    df_vals = [func_prime(x) for x in x_vals]
    
    critical_points = []
    
    # Find sign changes in derivative
    for i in range(len(df_vals) - 1):
        if df_vals[i] * df_vals[i + 1] < 0:  # Sign change detected
            # Use bisection to refine the root location
            a, b = x_vals[i], x_vals[i + 1]
            
            for _ in range(50): 
                c = (a + b) / 2
                df_c = func_prime(c)
                
                if abs(df_c) < 1e-10:
                    break
                    
                if func_prime(a) * df_c < 0:
                    b = c
                else:
                    a = c
            
            root = (a + b) / 2
            f_val = func(root)
            
            # Classify as minimum or maximum using second derivative
            ddf_val = ddf(root)
            if ddf_val > 1e-8:
                point_type = "minimum"
            elif ddf_val < -1e-8:
                point_type = "maximum"
            else:
                point_type = "inflection"
            
            critical_points.append({
                'x': root,
                'f_x': f_val,
                'type': point_type,
                'ddf': ddf_val
            })
    
    return critical_points

def create_brackets_around_critical_points(critical_points, bracket_width=0.5):
    """Create bracketing intervals around each critical point"""
    brackets = []
    
    for cp in critical_points:
        x_center = cp['x']
        
        # Create bracket around critical point
        a = x_center - bracket_width
        c = x_center + bracket_width
        b = x_center
        
        # Ensure we have a valid bracket for the optimization type
        if cp['type'] == 'minimum':
            # For minimum: ensure f(b) < f(a) and f(b) < f(c)
            fa, fb, fc = f(a), f(b), f(c)
            if not (fb < fa and fb < fc):
                # Adjust bracket width
                for width in [0.3, 0.2, 0.1]:
                    a = x_center - width
                    c = x_center + width
                    fa, fc = f(a), f(c)
                    if fb < fa and fb < fc:
                        break
        
        brackets.append({
            'critical_point': cp,
            'bracket': (a, b, c),
            'type': cp['type']
        })
    
    return brackets
    
# Find all critical points
critical_points = find_critical_points(f, df) 
print("True Critical Points:")
for i, cp in enumerate(critical_points):
    print(f"{i+1}. x = {cp['x']:.8f}, f(x) = {cp['f_x']:.8f}, type = {cp['type']}")
print()

# Create brackets around each critical point
brackets = create_brackets_around_critical_points(critical_points)
    
# Test results storage
results = []
    
for i, bracket_info in enumerate(brackets):
    cp = bracket_info['critical_point']
    a, b, c = bracket_info['bracket']
    cp_type = bracket_info['type']
        
    print(f"Critical Point {i+1}: {cp_type} at true critical point x = {cp['x']:.8f}")
    print(f"a: {a:.8f}")
    print(f"b: {b:.8f}")   
    print(f"c: {c:.8f}")
        
    # Choose function to optimize based on type
    if cp_type == 'minimum':
        opt_func = f
        opt_df = df
        opt_ddf = ddf
    else:  # maximum
        opt_func = lambda x: -f(x)
        opt_df = lambda x: -df(x)
        opt_ddf = lambda x: -ddf(x)
        
    method_results = {}
        
    # Golden Section Search
    x_gs, iter_gs = gss(opt_func, a, c, tol=1e-6)
    f_gs = f(x_gs)  # Always report original function value
    error_gs = abs(x_gs - cp['x'])
    method_results['gss'] = {'x': x_gs, 'f_x': f_gs, 'iter': iter_gs, 'error': error_gs}
    print(f"GSS: x={x_gs:.8f}, f(x)={f_gs:.8f}, error={error_gs:.2e}, iterations={iter_gs}")
        
    # Successive Parabolic Interpolation
    x_list, iter_spi = spi(opt_func, a-0.1, b, c+0.1, tol=1e-6)
    x_spi = x_list[-1] if x_list else None
    f_spi = f(x_spi) if x_spi is not None else None
    error_spi = abs(x_spi - cp['x']) if x_spi is not None else float('inf')
    method_results['spi'] = {'x': x_spi, 'f_x': f_spi, 'iter': iter_spi, 'error': error_spi}
    print(f"SPI: x={x_spi:.8f}, f(x)={f_spi:.8f}, error={error_spi:.2e}, iterations={iter_spi}")

    # Newton's Method
    x_newton, f_newton_opt, iter_newton = newton_method(opt_func, opt_df, opt_ddf, b, tol=1e-6)
    f_newton = f(x_newton)  # Always report original function value
    error_newton = abs(x_newton - cp['x'])
    method_results['newton'] = {'x': x_newton, 'f_x': f_newton, 'iter': iter_newton, 'error': error_newton}
    print(f"Newton: x={x_newton:.8f}, f(x)={f_newton:.8f}, error={error_newton:.2e}, iterations={iter_newton}")
        
    print()
        
    results.append({
        'critical_point': cp,
        'methods': method_results
    })
    
methods = ['gss', 'spi', 'newton']
method_names = ['Golden Section Search', 'Successive Parabolic Interpolation', "Newton's Method"]
    
for i, method in enumerate(methods):
    print(f"{method_names[i]}:")
        
    errors = []
    iterations = []
        
    for result in results:
        method_data = result['methods'][method]
        if method_data is not None:
            errors.append(method_data['error'])
            iterations.append(method_data['iter'])
     
    print(f"  Average error: {np.mean(errors):.2e}")
    print(f"  Max error: {max(errors):.2e}")
    print(f"  Min error: {min(errors):.2e}")
    print(f"  Average iterations: {np.mean(iterations):.1f}")
    print(f"  Max iterations: {max(iterations)}")
    print(f"  Min iterations: {min(iterations)}")

    print()