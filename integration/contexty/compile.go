package ragycontext

import (
	"context"
	"slices"
	"strings"

	"github.com/skosovsky/contexty"

	ragy "github.com/skosovsky/ragy"
	"github.com/skosovsky/ragy/access"
	"github.com/skosovsky/ragy/retrieval"
)

// CheckCompiled verifies one public role/text buffer against the original
// projection and actual compilation. A missing ID is never rescued by matching
// text elsewhere. The host must recheck the binding before sending the same wire.
func CheckCompiled(
	ctx context.Context,
	read access.Binding,
	messageID, expectedPublic string,
	payload contexty.AbstractPayload,
	wire string,
) (retrieval.DeliveryState, error) {
	if err := read.Check(ctx); err != nil {
		return "", err
	}
	state, err := compiledState(messageID, expectedPublic, payload, wire)
	if gate := read.Check(ctx); gate != nil {
		return "", gate
	}
	return state, err
}

func compiledState(
	id, expected string,
	payload contexty.AbstractPayload,
	wire string,
) (retrieval.DeliveryState, error) {
	if strings.TrimSpace(id) == "" || expected == "" {
		return "", ragy.ErrInvalidArgument
	}
	state := retrieval.DeliveryMissing
	if slices.ContainsFunc(payload.System, func(m contexty.Message) bool { return m.ID == id }) {
		return "", ragy.ErrProtocol
	}
	for _, segment := range [][]contexty.Message{payload.History, payload.Memory, payload.Tools} {
		for _, m := range segment {
			if m.ID != id {
				continue
			}
			if state == retrieval.DeliveryConfirmed || len(m.Parts) != 1 {
				return "", ragy.ErrProtocol
			}
			part, ok := m.Parts[0].(contexty.TextPart)
			if !ok {
				return "", ragy.ErrProtocol
			}
			public, err := PublicJSON(m.Role, part.Text)
			if err != nil || string(public) != expected || wire != expected {
				return "", ragy.ErrProtocol
			}
			state = retrieval.DeliveryConfirmed
		}
	}
	return state, nil
}
