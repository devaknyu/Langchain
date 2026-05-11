from langchain_community.document_loaders import PyPDFLoader, DirectoryLoader

loader = DirectoryLoader(
    path = 'sample',
    glob = '*.pdf',
    loader_cls= PyPDFLoader
)

docs = loader.load()

print(docs[0].metadata)