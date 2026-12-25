module github.com/skosovsky/ragy/examples/rerankers

go 1.27.5

replace github.com/skosovsky/ragy => ../..

replace github.com/skosovsky/ragy/adapters/cohere => ../../adapters/cohere

replace github.com/skosovsky/ragy/adapters/jina => ../../adapters/jina

replace github.com/skosovsky/ragy/adapters/tei => ../../adapters/tei

require (
	github.com/cohere-ai/cohere-go/v2 v2.20.1
	github.com/skosovsky/ragy v0.0.0
	github.com/skosovsky/ragy/adapters/cohere v0.0.0
	github.com/skosovsky/ragy/adapters/jina v0.0.0
	github.com/skosovsky/ragy/adapters/tei v0.0.0
)

require (
	github.com/aws/aws-sdk-go-v2 v1.51.2 // indirect
	github.com/aws/smithy-go v1.32.1 // indirect
	github.com/google/uuid v1.6.0 // indirect
)
