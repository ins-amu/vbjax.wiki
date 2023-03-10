This is just a test of putting notebooks in the wiki.  It seems to work fine with the conventions 

- use `foo-bar.ipynb` style title to get page named "foo bar"
- use `jupyter nbconvert foo-bar.ipynb --to markdown` and `git add` files
- link to page with just `[Foo bar](foo-bar)` i.e. no extension

Links between notebooks should work once notebooks lowered to Markdown, e.g.

- [Test nb links](test-nb-links)

# Getting set up


```python
%pylab inline
%config InlineBackend.figure_format='retina'
import jax
import jax.numpy as np
```

    %pylab is deprecated, use %matplotlib inline and import the required libraries.
    Populating the interactive namespace from numpy and matplotlib


# Timing & random numbers


```python
def f(key):
    z = jax.random.normal(key, shape=(1024, 1024))
    return jax.lax.psum(z, 'i')

key = jax.random.PRNGKey(42)
keys = jax.random.split(key, jax.local_device_count())

%timeit jax.pmap(f, 'i')(keys)
```

    3.64 ms ± 278 µs per loop (mean ± std. dev. of 7 runs, 100 loops each)


# A figure


```python
plot(jax.random.normal(key, shape=(512,)))
```




    [<matplotlib.lines.Line2D at 0x138a03cd0>]




    
![png](test-wiki_files/test-wiki_5_1.png)
    


# An equation
With generalized neural masses, we wish to estimate an arbitrary $f$ for the equation,

$\dot{\xi} = f(\xi)$
