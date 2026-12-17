from setuptools import setup, find_packages
from typing import List

def get_requirements(file_path: str) -> List[str]:

    requirements_lst = []

    try:
        with open(file_path) as file:
            requirements = file.readlines()
            for  line in requirements:
                requirement=line.strip()

                if  requirement and requirement!= "-e .":
                    requirements_lst.append(requirement)
        
    except FileNotFoundError:
        print(f"File {file_path} not found.")
    return requirements_lst


setup(name="networksecurity",
      version="0.1.0",
      description="Network Security Package",
    author_email="knaveengowda42@gmail.com",
      author="naveen gowda",
      packages=find_packages(),
      install_requires=get_requirements("requirements.txt"))