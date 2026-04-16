import setuptools

if __name__ == "__main__":
    setuptools.setup(
    packages=setuptools.find_packages(
        # All keyword arguments below are optional:
        where='src',  # '.' by default
        include=['*'],  # ['*'] by default
        exclude=[],  # empty by default
    )
)
