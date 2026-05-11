from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size = 300,
    chunk_overlap = 0
)

text = """The pitch, a green cathedral under light,
The crowd, a breathing beast of shared desire.
Twenty-two souls step into sacred rite,
To chase a dream across a field of fire.

A sphere of leather, restless and unfurled,
Becomes the sun, the compass, and the key.
It spins a tale across the turning world,
From keeper's hands to net's finality."""

chunks =  splitter.split_text(text)

print(len(chunks))
print(chunks)