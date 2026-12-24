package providerhttp

import (
	"errors"
	"testing"

	ragy "github.com/skosovsky/ragy"
)

func TestReceiverChoosesTheTopLevelValue(t *testing.T) {
	for name, c := range map[string]struct {
		body string
		list bool
		want error
	}{
		"array for a slice":   {" [{\"value\":7},{\"value\":8}]\n", true, nil},
		"empty array":         {`[]`, true, nil},
		"object for a slice":  {`{"value":7}`, true, ragy.ErrProtocol},
		"null for a slice":    {`null`, true, ragy.ErrProtocol},
		"tail after an array": {`[] []`, true, ragy.ErrProtocol},
		"cut array":           {`[{"value":7}`, true, ragy.ErrProtocol},
		"nothing":             {` `, true, ragy.ErrProtocol},
		"array for an object": {`[]`, false, ragy.ErrProtocol},
		"object":              {`{"value":7}`, false, nil},
	} {
		t.Run(name, func(t *testing.T) {
			// Arrange
			var out any = &envelope{}
			if c.list {
				out = &[]envelope{}
			}

			// Act
			err := decode([]byte(c.body), out)

			// Assert
			if !errors.Is(err, c.want) {
				t.Fatalf("%v, want %v", err, c.want)
			}
		})
	}
}
