from typing import TypedDict

class person(TypedDict):
    name: str
    age: int

p1: person = {'name': 'devak', 'age': 23}

print (p1)