//go:build integration

package pdf_test

import (
	"bytes"
	"compress/zlib"
	"encoding/ascii85"
	"encoding/binary"
	"fmt"
)

// A few kilobytes expand to 80 MB of "z", each worth four more bytes.
const ascii85Shorthand = 20_000_000

func pdfStream(entries string, data []byte) []byte {
	return fmt.Appendf(nil, "<<%s/Length %d>>stream\n%s\nendstream", entries, len(data), data)
}

func ascii85Page(entries string) []byte {
	var encoded bytes.Buffer
	writer := ascii85.NewEncoder(&encoded)
	_, _ = writer.Write([]byte("BT /F 12 Tf 20 100 Td (Alpha) Tj ET"))
	_ = writer.Close()
	encoded.WriteString("~>")
	return pdfStream(entries+"/Filter/ASCII85Decode", encoded.Bytes())
}

func ascii85Bomb(entries string) []byte {
	var packed bytes.Buffer
	writer := zlib.NewWriter(&packed)
	_, _ = writer.Write(append(bytes.Repeat([]byte("z"), ascii85Shorthand), "~>"...))
	_ = writer.Close()
	return pdfStream(entries+"/Filter[/FlateDecode/ASCII85Decode]", packed.Bytes())
}

func damagedASCII85(entries string) []byte {
	return pdfStream(entries+"/Filter/ASCII85Decode", []byte("\x7f\x7f\x7f\x7f\x7f~>"))
}

func twoImages(entries string) []byte {
	return pdfStream(entries, bytes.Repeat([]byte("q 9 0 0 9 9 9 cm BI /W 1 /H 1 /BPC 8 /CS /G ID x EI Q\n"), 2))
}

// ascii85PDF returns a one-page PDF. When members is set, the page tree lives in
// that object stream, which pypdf has to decode.
func ascii85PDF(content, members func(string) []byte) []byte {
	const size, treeObject, streamObject = 8, 2, 6
	objects := map[int][]byte{
		1: []byte("<</Type/Catalog/Pages 2 0 R>>"),
		2: []byte("<</Type/Pages/Count 1/Kids[3 0 R]>>"),
		3: []byte("<</Type/Page/Parent 2 0 R/MediaBox[0 0 200 200]/Contents 4 0 R" +
			"/Resources<</Font<</F 5 0 R>>>>>>"),
		4: content(""),
		5: []byte("<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>"),
	}
	if members != nil {
		delete(objects, treeObject)
		objects[streamObject] = members("/Type/ObjStm/N 1/First 4")
	}
	var out bytes.Buffer
	out.WriteString("%PDF-1.5\n")
	var rows []byte
	for number := range size {
		row := make([]byte, 6)
		body, exists := objects[number]
		switch {
		case exists || number == size-1:
			row[0] = 1
			binary.BigEndian.PutUint32(row[1:], uint32(out.Len()))
			if exists {
				fmt.Fprintf(&out, "%d 0 obj\n%s\nendobj\n", number, body)
			}
		case number == treeObject:
			row[0] = 2
			binary.BigEndian.PutUint32(row[1:], streamObject)
		}
		rows = append(rows, row...)
	}
	start := out.Len()
	table := pdfStream("/Type/XRef/W[1 4 1]/Size 8/Root 1 0 R", rows)
	fmt.Fprintf(&out, "7 0 obj\n%s\nendobj\nstartxref\n%d\n%%%%EOF", table, start)
	return out.Bytes()
}
