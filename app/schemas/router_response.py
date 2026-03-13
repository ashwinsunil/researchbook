from pydantic import BaseModel
from typing import Literal


class RouterResponse(BaseModel):
    route: Literal["RAGFusion", "Multi-query", "Decomposition", "Step-back"]
