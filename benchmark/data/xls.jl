# A minimal reader for the one legacy Excel file the benchmark needs, the UCI
# Concrete Compressive Strength workbook (Concrete_Data.xls): an OLE2 compound
# file holding a BIFF8 "Workbook" stream. It reads the cells of the first
# worksheet and nothing else. It is a parser of untrusted bytes: it executes
# nothing, follows no link, and stops with an error on any structure it does
# not recognise rather than guessing.
#
# Formats, from the published specifications:
# - Compound File Binary format: Microsoft, [MS-CFB], sections 2.2 (header),
#   2.3 (FAT), 2.6 (directory entries).
# - BIFF8 records: Microsoft, [MS-XLS], sections 2.4.21 (BOF), 2.4.180 (NUMBER),
#   2.4.220 (RK), 2.5.218 (RkNumber), 2.4.175 (MulRk), 2.4.149 (LabelSst),
#   2.4.265 (SST), 2.5.293 (XLUnicodeRichExtendedString), 2.4.58 (Continue),
#   2.4.127 (Formula).

module XLSReader

const CFB_SIGNATURE = UInt8[0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1]
const END_OF_CHAIN = 0xFFFFFFFE
const FREE_SECT = 0xFFFFFFFF

u16(b, i) = UInt16(b[i]) | UInt16(b[i + 1]) << 8
u32(b, i) = UInt32(b[i]) | UInt32(b[i + 1]) << 8 | UInt32(b[i + 2]) << 16 | UInt32(b[i + 3]) << 24
f64(b, i) = reinterpret(Float64, UInt64(u32(b, i)) | UInt64(u32(b, i + 4)) << 32)

"The bytes of the stream called `name` (or one of `names`) in a compound file."
function cfb_stream(bytes::Vector{UInt8}, names)
    length(bytes) >= 512 && bytes[1:8] == CFB_SIGNATURE ||
        error("not an OLE2 compound file")
    shift = u16(bytes, 0x1E + 1)
    shift in (9, 12) || error("unsupported sector shift $shift")
    ssz = 1 << shift
    nfat = u32(bytes, 0x2C + 1)
    first_dir = u32(bytes, 0x30 + 1)
    cutoff = u32(bytes, 0x38 + 1)
    first_difat = u32(bytes, 0x44 + 1)
    ndifat = u32(bytes, 0x48 + 1)
    sector(s) = begin
        start = (Int(s) + 1) * ssz + 1
        start + ssz - 1 <= length(bytes) || error("sector $s lies outside the file")
        view(bytes, start:(start + ssz - 1))
    end
    # The FAT sectors: 109 in the header, the rest in a DIFAT chain.
    fat_sectors = UInt32[]
    for k in 0:108
        s = u32(bytes, 0x4C + 4k + 1)
        s == FREE_SECT && break
        push!(fat_sectors, s)
    end
    d = first_difat
    for _ in 1:ndifat
        (d == END_OF_CHAIN || d == FREE_SECT) && break
        sec = sector(d)
        for k in 0:(ssz ÷ 4 - 2)
            s = u32(sec, 4k + 1)
            s == FREE_SECT || push!(fat_sectors, s)
        end
        d = u32(sec, ssz - 3)
    end
    length(fat_sectors) == nfat || error("FAT sector count $(length(fat_sectors)) ≠ header $nfat")
    fat = UInt32[]
    for s in fat_sectors
        sec = sector(s)
        for k in 0:(ssz ÷ 4 - 1)
            push!(fat, u32(sec, 4k + 1))
        end
    end
    function chain(start)
        out = UInt8[]
        s = start
        seen = Set{UInt32}()
        while s != END_OF_CHAIN
            s in seen && error("cycle in a sector chain")
            push!(seen, s)
            Int(s) + 1 <= length(fat) || error("sector $s outside the FAT")
            append!(out, sector(s))
            s = fat[Int(s) + 1]
        end
        return out
    end
    dir = chain(first_dir)
    for off in 0:128:(length(dir) - 128)
        namelen = Int(u16(dir, off + 0x40 + 1))
        namelen < 2 && continue
        name = transcode(String, [u16(dir, off + 2k + 1) for k in 0:(namelen ÷ 2 - 2)])
        dir[off + 0x42 + 1] == 0x02 || continue          # a stream
        name in names || continue
        start = u32(dir, off + 0x74 + 1)
        size = Int(u32(dir, off + 0x78 + 1))
        size >= cutoff || error("stream $name is in the mini stream, which is not supported")
        data = chain(start)
        length(data) >= size || error("stream $name is shorter than its declared size")
        return data[1:size]
    end
    error("no stream named $(join(names, " or ")) in the compound file")
end

# BIFF8 records as (type, payload) pairs.
function records(stream::Vector{UInt8})
    out = Tuple{UInt16, Vector{UInt8}}[]
    i = 1
    while i + 3 <= length(stream)
        type = u16(stream, i)
        len = Int(u16(stream, i + 2))
        i + 3 + len <= length(stream) || error("a BIFF record overruns the stream")
        push!(out, (type, stream[(i + 4):(i + 3 + len)]))
        i += 4 + len
    end
    return out
end

function rk_value(rk::UInt32)
    v = if rk & 0x02 != 0
        Float64(reinterpret(Int32, rk) >> 2)
    else
        reinterpret(Float64, UInt64(rk & 0xFFFFFFFC) << 32)
    end
    return rk & 0x01 != 0 ? v / 100 : v
end

# The shared string table, given the SST payload and its CONTINUE payloads.
# Character data that crosses a record boundary resumes with a new option
# byte; all other fields simply continue in the next record.
function shared_strings(segments::Vector{Vector{UInt8}})
    seg, pos = 1, 1
    function take(n)
        out = UInt8[]
        while n > 0
            pos > length(segments[seg]) && (seg += 1; pos = 1)
            seg <= length(segments) || error("SST ends early")
            k = min(n, length(segments[seg]) - pos + 1)
            append!(out, segments[seg][pos:(pos + k - 1)])
            pos += k
            n -= k
        end
        return out
    end
    header = take(8)
    unique_count = Int(u32(header, 5))
    strings = String[]
    for _ in 1:unique_count
        cch = Int(u16(take(2), 1))
        flags = take(1)[1]
        wide = flags & 0x01 != 0
        runs = flags & 0x08 != 0 ? Int(u16(take(2), 1)) : 0
        ext = flags & 0x04 != 0 ? Int(u32(take(4), 1)) : 0
        chars = UInt16[]
        remaining = cch
        while remaining > 0
            if pos > length(segments[seg])
                seg += 1
                pos = 1
                seg <= length(segments) || error("SST ends early")
                wide = take(1)[1] & 0x01 != 0
            end
            avail = (length(segments[seg]) - pos + 1) ÷ (wide ? 2 : 1)
            k = min(remaining, avail)
            k == 0 && error("malformed SST character run")
            raw = take(k * (wide ? 2 : 1))
            for c in 1:k
                push!(chars, wide ? u16(raw, 2c - 1) : UInt16(raw[c]))
            end
            remaining -= k
        end
        take(4 * runs)
        take(ext)
        push!(strings, transcode(String, chars))
    end
    return strings
end

"""
    read_first_sheet(bytes) -> Dict{Tuple{Int,Int},Union{Float64,String}}

The cells of the first worksheet, keyed by zero-based (row, column). Numeric
cells are `Float64` exactly as stored; text cells are `String`. Any other
kind of cell (boolean, error, inline label) is an error.
"""
function read_first_sheet(bytes::Vector{UInt8})
    stream = cfb_stream(bytes, ("Workbook", "Book"))
    recs = records(stream)
    isempty(recs) || recs[1][1] == 0x0809 || error("the stream does not start with a BOF record")
    sst = String[]
    cells = Dict{Tuple{Int, Int}, Union{Float64, String}}()
    i = 1
    # Workbook globals: collect the SST.
    while i <= length(recs)
        type, data = recs[i]
        if type == 0x00FC
            segments = [data]
            while i + 1 <= length(recs) && recs[i + 1][1] == 0x003C
                i += 1
                push!(segments, recs[i][2])
            end
            sst = shared_strings(segments)
        elseif type == 0x000A
            i += 1
            break
        end
        i += 1
    end
    # The first worksheet substream.
    while i <= length(recs) && !(recs[i][1] == 0x0809 && u16(recs[i][2], 3) == 0x0010)
        i += 1
    end
    i <= length(recs) || error("no worksheet substream")
    i += 1
    while i <= length(recs)
        type, d = recs[i]
        type == 0x000A && break
        if type == 0x0203                      # NUMBER
            cells[(Int(u16(d, 1)), Int(u16(d, 3)))] = f64(d, 7)
        elseif type == 0x027E                  # RK
            cells[(Int(u16(d, 1)), Int(u16(d, 3)))] = rk_value(u32(d, 7))
        elseif type == 0x00BD                  # MULRK
            row, first = Int(u16(d, 1)), Int(u16(d, 3))
            last = Int(u16(d, length(d) - 1))
            for (k, col) in enumerate(first:last)
                cells[(row, col)] = rk_value(u32(d, 5 + 6 * (k - 1) + 2))
            end
        elseif type == 0x00FD                  # LABELSST
            index = Int(u32(d, 7))
            index < length(sst) || error("LABELSST index outside the SST")
            cells[(Int(u16(d, 1)), Int(u16(d, 3)))] = sst[index + 1]
        elseif type == 0x0006                  # FORMULA: only a cached number
            u16(d, 13) == 0xFFFF && error("a formula cell holds a non-numeric result")
            cells[(Int(u16(d, 1)), Int(u16(d, 3)))] = f64(d, 7)
        elseif type in (0x0204, 0x0205, 0x00D6)  # LABEL, BOOLERR, RSTRING
            error("unsupported cell record 0x$(string(type, base = 16))")
        end
        i += 1
    end
    return cells
end

end # module
