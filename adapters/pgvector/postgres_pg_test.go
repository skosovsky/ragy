//go:build integration

package pgvector

import (
	"context"
	"crypto/rand"
	"os/exec"
	"strings"
	"testing"
	"time"
)

const postgresTestImage = "pgvector/pgvector@sha256:63e9cea029fb69c2afb405eadc3e39e40d0619028d7745d203c04fd3352d3f2d"

func postgresCommand(ctx context.Context, args ...string) ([]byte, error) {
	ctx, cancel := context.WithTimeout(ctx, 30*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, "docker", args...)
	cmd.WaitDelay = 5 * time.Second
	return cmd.CombinedOutput()
}

func newPostgresDB(t *testing.T) *psqlDB {
	t.Helper()
	if out, err := postgresCommand(t.Context(), "info"); err != nil {
		t.Fatalf("integration_pg requires a running Docker daemon: %v\n%s", err, out)
	}
	name := "ragy-pg-" + strings.ToLower(rand.Text())
	owner := strings.ToLower(rand.Text())
	// Resolve the immutable container ID by a fresh owner label even when
	// Docker creates the container but loses the response.
	t.Cleanup(func() { removePostgres(t, owner) })
	out, err := postgresCommand(t.Context(), "run", "-d", "--network", "none", "--name", name,
		"--label", "ragy.test=postgres", "--label", "ragy.owner="+owner,
		"-e", "POSTGRES_PASSWORD=ragy-test", "-e", "POSTGRES_DB=ragy", postgresTestImage)
	if err != nil {
		t.Fatalf("start PostgreSQL: %v\n%s", err, out)
	}
	identity, err := postgresCommand(
		t.Context(),
		"inspect",
		"--format",
		`{{.Id}} {{.HostConfig.NetworkMode}} {{index .Config.Labels "ragy.owner"}}`,
		name,
	)
	fields := strings.Fields(string(identity))
	if err != nil || len(fields) != 3 || fields[1] != "none" || fields[2] != owner {
		t.Fatalf("container ownership or network mismatch: %v", err)
	}
	name = fields[0]
	ready, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	ticker := time.NewTicker(time.Second)
	defer ticker.Stop()
	for {
		// The temporary initdb server exposes only a Unix socket. Wait for final TCP readiness.
		if _, err := postgresCommand(
			ready,
			"exec",
			name,
			"pg_isready",
			"-h",
			"127.0.0.1",
			"-U",
			"postgres",
			"-d",
			"ragy",
		); err == nil {
			break
		}
		state, err := postgresCommand(ready, "inspect", "--format", "{{.State.Running}}", name)
		if err != nil || strings.TrimSpace(string(state)) != "true" {
			logs, _ := postgresCommand(t.Context(), "logs", name)
			t.Fatalf("PostgreSQL readiness failed: %v\n%s\n%s", err, state, logs)
		}
		select {
		case <-ready.Done():
			logs, _ := postgresCommand(t.Context(), "logs", name)
			t.Fatalf("PostgreSQL readiness deadline: %v\n%s", ready.Err(), logs)
		case <-ticker.C:
		}
	}
	db := &psqlDB{container: name}
	if _, err := db.command(t.Context(), "CREATE EXTENSION IF NOT EXISTS vector;"); err != nil {
		t.Fatal(err)
	}
	versions, err := db.command(
		t.Context(),
		"SELECT current_setting('server_version_num'),extversion FROM pg_extension WHERE extname='vector';",
	)
	if err != nil || len(versions) != 1 || len(versions[0]) != 2 || versions[0][0] != "180007" ||
		versions[0][1] != "1.0.0" {
		t.Fatalf("unexpected server or extension: %v %v", versions, err)
	}
	return db
}

func removePostgres(t *testing.T, owner string) {
	t.Helper()
	ctx := context.Background()
	found, err := postgresCommand(ctx, "ps", "-aq", "--no-trunc", "--filter", "label=ragy.owner="+owner)
	if err != nil {
		t.Errorf("lookup PostgreSQL fixture: %v", err)
		return
	}
	for _, id := range strings.Fields(string(found)) {
		if len(id) != 64 || strings.Trim(id, "0123456789abcdef") != "" {
			t.Errorf("invalid container ID")
			continue
		}
		if out, err := postgresCommand(ctx, "rm", "-fv", id); err != nil {
			t.Errorf("PostgreSQL cleanup: %v %s", err, out)
		}
	}
}
