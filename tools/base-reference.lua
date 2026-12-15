-- Writes HarfBuzz's reading of the BASE tables of fonts for
-- tests/baselines.rs.
--
-- Usage: luajit tools/base-reference.lua OUT NAME=DIR...
--
-- For each TrueType or OpenType file in each directory DIR, at most 1 MiB,
-- with a BASE table in any of its faces, writes OUT/NAME/<file name>.txt:
-- for each face with one, at the default location, at each named
-- instance, and at each axis's minimum and maximum with the others at
-- their defaults, what the system HarfBuzz library's
-- hb_ot_layout_get_baseline and hb_ot_layout_get_font_extents give, in
-- font units to 1/64, for each axis (h, horizontal; v, vertical), for each
-- script the axis lists, DFLT, and zzzz, a script no table lists: each
-- registered baseline tag, each tag the axis lists, and zzzz; and the
-- extents for the default language, each language system the script's
-- record lists, and ZZZ , which none lists. Lines:
--
--     face INDEX
--     location TAG=VALUE ...      (user coordinates, each tag's four bytes in
--                                 hex; none at the default)
--     axis h|v
--     tags TAG...                 (the axis's baseline tags, in order)
--     scripts TAG...              (the axis's scripts, in order)
--     script TAG
--     baseline TAG VALUE|none
--     extents LANGUAGE MIN MAX|none
--
-- Tags are written as their four characters, a space as "_". The lists of
-- scripts, baseline tags, and language systems are read from the table's
-- bytes; a list that does not fit is read as far as it does.

local ffi = require("ffi")

ffi.cdef([[
typedef struct hb_blob_t hb_blob_t;
typedef struct hb_face_t hb_face_t;
typedef struct hb_font_t hb_font_t;
typedef struct { uint32_t tag; float value; } hb_variation_t;
typedef struct {
    unsigned int axis_index;
    uint32_t tag;
    unsigned int name_id;
    int flags;
    float min_value;
    float default_value;
    float max_value;
    unsigned int spare[8]; /* room for fields a later version adds */
} hb_ot_var_axis_info_t;
typedef struct {
    int32_t ascender;
    int32_t descender;
    int32_t line_gap;
    int32_t reserved[9];
} hb_font_extents_t;

hb_blob_t *hb_blob_create_from_file_or_fail(const char *file_name);
void hb_blob_destroy(hb_blob_t *blob);
const char *hb_blob_get_data(hb_blob_t *blob, unsigned int *length);
unsigned int hb_face_count(hb_blob_t *blob);
hb_face_t *hb_face_create(hb_blob_t *blob, unsigned int index);
void hb_face_destroy(hb_face_t *face);
hb_blob_t *hb_face_reference_table(const hb_face_t *face, uint32_t tag);
unsigned int hb_face_get_upem(const hb_face_t *face);
hb_font_t *hb_font_create(hb_face_t *face);
void hb_font_destroy(hb_font_t *font);
void hb_font_set_scale(hb_font_t *font, int x_scale, int y_scale);
void hb_font_set_variations(hb_font_t *font, const hb_variation_t *variations,
    unsigned int variations_length);
int hb_ot_layout_get_baseline(hb_font_t *font, uint32_t baseline_tag, int direction,
    uint32_t script_tag, uint32_t language_tag, int32_t *coord);
int hb_ot_layout_get_font_extents(hb_font_t *font, int direction, uint32_t script_tag,
    uint32_t language_tag, hb_font_extents_t *extents);
unsigned int hb_ot_var_get_axis_count(hb_face_t *face);
unsigned int hb_ot_var_get_axis_infos(hb_face_t *face, unsigned int start_offset,
    unsigned int *axes_count, hb_ot_var_axis_info_t *axes_array);
unsigned int hb_ot_var_get_named_instance_count(hb_face_t *face);
unsigned int hb_ot_var_named_instance_get_design_coords(hb_face_t *face,
    unsigned int instance_index, unsigned int *coords_length, float *coords);
]])

-- The library by its development name, else by its run-time name.
local found, hb = pcall(ffi.load, "harfbuzz")
if not found then
    hb = ffi.load("libharfbuzz.so.0")
end

local MAX_SIZE = 1024 * 1024
local MAX_INSTANCES = 8
-- HarfBuzz's positions at 64 times the units per em: font units to 1/64.
local SCALE = 64
-- hb_direction_t's HB_DIRECTION_LTR and HB_DIRECTION_TTB.
local DIRECTIONS = { { "h", 4 }, { "v", 6 } }
local REGISTERED = { "hang", "icfb", "icft", "ideo", "idtp", "math", "romn" }

-- `value` with nine significant digits. O(1).
local function number(value)
    return string.format("%.9g", value)
end

-- The tag of four characters `text` as a number. O(1).
local function tag(text)
    local a, b, c, d = text:byte(1, 4)
    return ((a * 256 + b) * 256 + c) * 256 + d
end

-- Tag `text` as written: a space as "_". O(1).
local function written(text)
    return (text:gsub(" ", "_"))
end

-- The big-endian 16-bit word at byte `at` (from 0) of `data`, nil past
-- its end. O(1).
local function word(data, at)
    if at < 0 or at + 2 > #data then
        return nil
    end
    local high, low = data:byte(at + 1, at + 2)
    return high * 256 + low
end

-- The table at the 16-bit offset at `at` of the table at `base`, nil for a
-- null offset or one past the data. O(1).
local function subtable(data, base, at)
    local offset = word(data, base + at)
    if not offset or offset == 0 or base + offset >= #data then
        return nil
    end
    return base + offset
end

-- The tags of the `count` records of `size` bytes at `at` of `data`, as
-- far as they fit. O(count).
local function tags(data, at, count, size)
    local list = {}
    for index = 0, count - 1 do
        local start = at + size * index
        if start + 4 > #data then
            break
        end
        list[#list + 1] = data:sub(start + 1, start + 4)
    end
    return list
end

-- What the axis table at `axis` of the BASE table `data` lists: its
-- baseline tags, and its scripts, each {tag, language tags}. O(s × l) for
-- s scripts and l language systems each.
local function read_axis(data, axis)
    local listed = { baselines = {}, scripts = {} }
    local tag_list = subtable(data, axis, 0)
    if tag_list then
        listed.baselines = tags(data, tag_list + 2, word(data, tag_list) or 0, 4)
    end
    local script_list = subtable(data, axis, 2)
    if not script_list then
        return listed
    end
    local count = word(data, script_list) or 0
    for index, script_tag in ipairs(tags(data, script_list + 2, count, 6)) do
        local languages = {}
        local script = subtable(data, script_list, 2 + 6 * (index - 1) + 4)
        if script then
            languages = tags(data, script + 6, word(data, script + 4) or 0, 6)
        end
        listed.scripts[#listed.scripts + 1] = { script_tag, languages }
    end
    return listed
end

-- `list` with each of `extra` not in it appended. O(n × e).
local function with(list, extra)
    local out, seen = {}, {}
    for _, item in ipairs(list) do
        if not seen[item] then
            out[#out + 1] = item
            seen[item] = true
        end
    end
    for _, item in ipairs(extra) do
        if not seen[item] then
            out[#out + 1] = item
            seen[item] = true
        end
    end
    return out
end

-- The face's axes, each {tag, min, default, max}. O(a) for a axes.
local function axes(face)
    local list = {}
    local info = ffi.new("hb_ot_var_axis_info_t[1]")
    local count = ffi.new("unsigned int[1]")
    for index = 0, hb.hb_ot_var_get_axis_count(face) - 1 do
        count[0] = 1
        hb.hb_ot_var_get_axis_infos(face, index, count, info)
        list[#list + 1] = {
            tag = info[0].tag,
            min = info[0].min_value,
            default = info[0].default_value,
            max = info[0].max_value,
        }
    end
    return list
end

-- The default, each named instance, and each axis's extremes, each a list
-- of {tag, value}. O(a × (i + 1)) for a axes and i named instances.
local function locations(face)
    local list = axes(face)
    local found = { {} }
    if #list == 0 then
        return found
    end
    local coords = ffi.new("float[?]", #list)
    local length = ffi.new("unsigned int[1]")
    local instances = math.min(hb.hb_ot_var_get_named_instance_count(face), MAX_INSTANCES)
    for instance = 0, instances - 1 do
        length[0] = #list
        hb.hb_ot_var_named_instance_get_design_coords(face, instance, length, coords)
        local location = {}
        for index = 1, length[0] do
            location[index] = { list[index].tag, coords[index - 1] }
        end
        found[#found + 1] = location
    end
    for _, axis in ipairs(list) do
        for _, value in ipairs({ axis.min, axis.max }) do
            if value ~= axis.default then
                found[#found + 1] = { { axis.tag, value } }
            end
        end
    end
    return found
end

-- Appends HarfBuzz's reading of `data`, the BASE table of `face`, at every
-- location to `out`. O(l × (s × (b + n))) for l locations, s scripts, b
-- baseline tags, and n language systems.
local function dump_face(face, data, out)
    local font = hb.hb_font_create(face)
    local upem = hb.hb_face_get_upem(face)
    hb.hb_font_set_scale(font, SCALE * upem, SCALE * upem)
    local listed = {}
    for index, direction in ipairs(DIRECTIONS) do
        local axis = subtable(data, 0, 2 + 2 * index)
        if axis then
            listed[#listed + 1] = { direction, read_axis(data, axis) }
        end
    end
    local coord = ffi.new("int32_t[1]")
    local extents = ffi.new("hb_font_extents_t[1]")
    for _, location in ipairs(locations(face)) do
        local settings = {}
        local variations = ffi.new("hb_variation_t[?]", math.max(#location, 1))
        for index, setting in ipairs(location) do
            variations[index - 1].tag = setting[1]
            variations[index - 1].value = setting[2]
            settings[index] = string.format("%08x=%s", setting[1], number(setting[2]))
        end
        hb.hb_font_set_variations(font, variations, #location)
        out[#out + 1] = "location " .. table.concat(settings, " ")
        for _, entry in ipairs(listed) do
            local direction, axis = entry[1], entry[2]
            out[#out + 1] = "axis " .. direction[1]
            local scripts, languages = {}, {}
            local listed_tags, listed_scripts = { "tags" }, { "scripts" }
            for _, baseline in ipairs(axis.baselines) do
                listed_tags[#listed_tags + 1] = written(baseline)
            end
            for _, script in ipairs(axis.scripts) do
                scripts[#scripts + 1] = script[1]
                languages[script[1]] = script[2]
                listed_scripts[#listed_scripts + 1] = written(script[1])
            end
            out[#out + 1] = table.concat(listed_tags, " ")
            out[#out + 1] = table.concat(listed_scripts, " ")
            for _, script in ipairs(with(scripts, { "DFLT", "zzzz" })) do
                out[#out + 1] = "script " .. written(script)
                for _, baseline in ipairs(with(axis.baselines, with(REGISTERED, { "zzzz" }))) do
                    local value = "none"
                    if hb.hb_ot_layout_get_baseline(font, tag(baseline), direction[2],
                        tag(script), tag("dflt"), coord) ~= 0 then
                        value = number(coord[0] / SCALE)
                    end
                    out[#out + 1] = "baseline " .. written(baseline) .. " " .. value
                end
                for _, language in ipairs(with({ "dflt" }, with(languages[script] or {}, { "ZZZ " }))) do
                    local value = "none"
                    if hb.hb_ot_layout_get_font_extents(font, direction[2], tag(script),
                        tag(language), extents) ~= 0 then
                        value = number(extents[0].descender / SCALE) .. " "
                            .. number(extents[0].ascender / SCALE)
                    end
                    out[#out + 1] = "extents " .. written(language) .. " " .. value
                end
            end
        end
    end
    hb.hb_font_destroy(font)
end

-- Writes the reference of the font file `path` when a face of it has a
-- BASE table. O(faces × dump_face).
local function dump(path, out_path)
    local out = {}
    local blob = hb.hb_blob_create_from_file_or_fail(path)
    if blob == nil then
        return
    end
    local length = ffi.new("unsigned int[1]")
    for index = 0, hb.hb_face_count(blob) - 1 do
        local face = hb.hb_face_create(blob, index)
        local table_blob = hb.hb_face_reference_table(face, tag("BASE"))
        local data = hb.hb_blob_get_data(table_blob, length)
        if length[0] > 0 then
            out[#out + 1] = "face " .. index
            dump_face(face, ffi.string(data, length[0]), out)
        end
        hb.hb_blob_destroy(table_blob)
        hb.hb_face_destroy(face)
    end
    hb.hb_blob_destroy(blob)
    if #out > 0 then
        local file = assert(io.open(out_path, "w"))
        file:write(table.concat(out, "\n"), "\n")
        file:close()
    end
end

-- `text` quoted for the shell. O(n) for n bytes.
local function quoted(text)
    return "'" .. text:gsub("'", "'\\''") .. "'"
end

-- Whether shell command `command` succeeded, as LuaJIT's os.execute
-- reports it with or without Lua 5.2 compatibility. O(the command).
local function succeeds(command)
    local status = os.execute(command)
    return status == 0 or status == true
end

-- The names of the font files in `directory` at most MAX_SIZE long, sorted.
-- O(n log n) for n entries.
local function font_files(directory)
    assert(succeeds("test -d " .. quoted(directory)), "no directory " .. directory)
    local names = {}
    local listing = assert(io.popen("ls -A " .. quoted(directory)))
    for name in listing:lines() do
        local lower = name:lower()
        if lower:match("%.ttf$") or lower:match("%.otf$") or lower:match("%.ttc$")
            or lower:match("%.otc$") then
            local file = io.open(directory .. "/" .. name, "rb")
            if file then
                local size = file:seek("end")
                file:close()
                if size and size <= MAX_SIZE then
                    names[#names + 1] = name
                end
            end
        end
    end
    listing:close()
    table.sort(names)
    return names
end

-- Writes the references of every font file named. O(files × dump).
local out_dir = assert(arg[1], "usage: base-reference.lua OUT NAME=DIR...")
for index = 2, #arg do
    local name, directory = arg[index]:match("^([^=]+)=(.*)$")
    assert(name, "an argument is not NAME=DIR: " .. arg[index])
    assert(succeeds("mkdir -p " .. quoted(out_dir .. "/" .. name)),
        "cannot create " .. out_dir .. "/" .. name)
    for _, file in ipairs(font_files(directory)) do
        dump(directory .. "/" .. file, out_dir .. "/" .. name .. "/" .. file .. ".txt")
    end
end
