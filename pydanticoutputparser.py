from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from dotenv import load_dotenv
from typing import Literal, Optional
from pydantic import BaseModel, Field

load_dotenv()

model = ChatGroq(model="openai/gpt-oss-20b")

class Person(BaseModel):
    name: str = Field(description="Person's name")
    age: int = Field(gt=18, description="Person's age, must be greater than 18")
    city: str = Field(description="City where the person lives")
    gender: Optional[Literal["Male", "Female"]] = Field(description="Person's gender")

parser = PydanticOutputParser(pydantic_object=Person)

template = PromptTemplate(
    template="Generate name, age, gender and city of a {place} person. \n {format_instruction}",
    input_variables=["place"],
    partial_variables={"format_instruction": parser.get_format_instructions()}
)

# prompt = template.invoke({"place": "British"})

# result = model.invoke(prompt)

# final_result = parser.parse(result.content)

# print(final_result)

chain = template | model | parser

result = chain.invoke({"place": "Japanese"})

print(result)