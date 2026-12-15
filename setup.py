from setuptools import setup, find_packages

setup(
    name    = "yprovtalk",
    version = "2.0.0",
    package_dir = {"": "src"},
    packages    = find_packages(where="src"),
    python_requires = ">=3.10",
    install_requires = [
        "flask>=3.0.0",
        "flask-cors>=4.0.0",
        "numpy>=1.26",
        "rank-bm25>=0.2.2",
        "requests>=2.31",
        "python-dotenv>=1.0.0",
    ],
    entry_points = {
        "console_scripts": [
            "yprovtalk = yprovtalk.server:main",
        ],
    },
    description = "RAG-based conversational agent over W3C PROV-JSON documents",
)
