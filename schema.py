from pydantic import BaseModel


class GetQuery(BaseModel):
    query : str

class ReturnQuery(BaseModel):
    query: str