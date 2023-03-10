# install shtns

SHTns is a fast library for spherical harmonic transforms
which is used in vbjax for some tests. 

### installing shtns on mac

In the Python environment,
```
brew install fftw
git clone https://bitbucket.org/nschaeff/shtns
./configure --enable-python --disable-simd --prefix=/opt/homebrew
make -j && make install && python setup.py install
```
