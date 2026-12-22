module github.com/skosovsky/ragy/examples/context-bridge

go 1.27.5

require (
	github.com/santhosh-tekuri/jsonschema/v6 v6.0.3
	github.com/skosovsky/contexty v0.14.0
	github.com/skosovsky/memy v0.4.2
	github.com/skosovsky/ragy v0.0.0
	github.com/skosovsky/ragy/integration/contexty v0.0.0
)

require golang.org/x/text v0.45.0 // indirect

replace github.com/skosovsky/ragy => ../..

replace github.com/skosovsky/ragy/integration/contexty => ../../integration/contexty
