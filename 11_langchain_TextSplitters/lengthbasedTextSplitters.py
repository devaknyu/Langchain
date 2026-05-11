from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader(file_path='sample-local-pdf.pdf')
document = loader.load()

splitter = CharacterTextSplitter(
    chunk_size = 100,
    chunk_overlap = 0,
    separator = ""
)

text = """The pitch, a green cathedral under light,
The crowd, a breathing beast of shared desire.
Twenty-two souls step into sacred rite,
To chase a dream across a field of fire.

A sphere of leather, restless and unfurled,
Becomes the sun, the compass, and the key.
It spins a tale across the turning world,
From keeper's hands to net's finality."""

#split = splitter.split_text(text)
result =splitter.split_documents(document)
print(result[0].page_content)
print(result[0].metadata)