from pydantic import BaseModel, Field, EmailStr
from typing import Optional

class Student(BaseModel):
    name: str = "devak"
    email: Optional[EmailStr] = None
    age: Optional[int] = None
    gpa: float = Field(gt=0, lt=4.0, description="GPA must be between 0 and 4.0", default=3.0)

new_student = {'name': 'swetha', 'email': 'hello@123.com'}

student = Student(**new_student)


json_data = student.model_dump_json()
dict_data = dict(student)
print(dict_data['name'])
