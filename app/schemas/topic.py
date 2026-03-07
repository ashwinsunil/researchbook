from pydantic import BaseModel, field_validator
import re


class Topic(BaseModel):
    name: str

    @field_validator("name")
    @classmethod
    def validate_name(cls, v):
        if not re.match("[0-9a-zA-Z_-]", v):
            raise ValueError("Invalid topic name.")
        return v
