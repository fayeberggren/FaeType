-- Writes reference outlines with HarfBuzz for tests/outlines.rs.
--
-- Usage: luajit tools/outline-reference.lua OUT NAME=DIR...
--
-- For each TrueType or OpenType file in each directory DIR, at most 1 MiB,
-- writes OUT/NAME/<file name>.txt: for each face, at the default location,
-- at each named instance, and at each axis's minimum and maximum with the
-- others at their defaults, every glyph's advance, its vertical origin
-- where the face's tables give one, and its outline in font units,
-- components decomposed, as the system HarfBuzz library's own font
-- functions draw it at that location. Lines:
--
--     face INDEX
--     location TAG=VALUE ...      (user coordinates, each tag's four bytes in
--                                 hex; none at the default)
--     glyph ID ADVANCE
--     origin Y                    (a face with VORG, or with vmtx and glyf;
--                                 HarfBuzz makes up any other's)
--     M x y | L x y | Q x1 y1 x y | C x1 y1 x2 y2 x y | Z
--     error MESSAGE               (HarfBuzz has no outline for the glyph)
--
-- A file in which HarfBuzz finds no face, or a face of which it draws no
-- glyph, is written as "face INDEX" and an error line.

local ffi = require("ffi")

ffi.cdef([[
typedef struct hb_blob_t hb_blob_t;
typedef struct hb_face_t hb_face_t;
typedef struct hb_font_t hb_font_t;
typedef struct hb_draw_funcs_t hb_draw_funcs_t;
typedef struct hb_draw_state_t hb_draw_state_t;
typedef void (*hb_destroy_func_t)(void *);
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
typedef void (*hb_draw_move_to_func_t)(hb_draw_funcs_t *, void *, hb_draw_state_t *,
    float, float, void *);
typedef void (*hb_draw_line_to_func_t)(hb_draw_funcs_t *, void *, hb_draw_state_t *,
    float, float, void *);
typedef void (*hb_draw_quadratic_to_func_t)(hb_draw_funcs_t *, void *, hb_draw_state_t *,
    float, float, float, float, void *);
typedef void (*hb_draw_cubic_to_func_t)(hb_draw_funcs_t *, void *, hb_draw_state_t *,
    float, float, float, float, float, float, void *);
typedef void (*hb_draw_close_path_func_t)(hb_draw_funcs_t *, void *, hb_draw_state_t *,
    void *);

const char *hb_version_string(void);
hb_blob_t *hb_blob_create_from_file_or_fail(const char *file_name);
void hb_blob_destroy(hb_blob_t *blob);
unsigned int hb_blob_get_length(hb_blob_t *blob);
unsigned int hb_face_count(hb_blob_t *blob);
hb_face_t *hb_face_create(hb_blob_t *blob, unsigned int index);
void hb_face_destroy(hb_face_t *face);
unsigned int hb_face_get_glyph_count(const hb_face_t *face);
hb_blob_t *hb_face_reference_table(const hb_face_t *face, uint32_t tag);
hb_font_t *hb_font_create(hb_face_t *face);
void hb_font_destroy(hb_font_t *font);
void hb_font_set_variations(hb_font_t *font, const hb_variation_t *variations,
    unsigned int variations_length);
int32_t hb_font_get_glyph_h_advance(hb_font_t *font, uint32_t glyph);
int hb_font_get_glyph_v_origin(hb_font_t *font, uint32_t glyph, int32_t *x, int32_t *y);
int hb_font_draw_glyph_or_fail(hb_font_t *font, uint32_t glyph, hb_draw_funcs_t *dfuncs,
    void *draw_data);
unsigned int hb_ot_var_get_axis_count(hb_face_t *face);
unsigned int hb_ot_var_get_axis_infos(hb_face_t *face, unsigned int start_offset,
    unsigned int *axes_count, hb_ot_var_axis_info_t *axes_array);
unsigned int hb_ot_var_get_named_instance_count(hb_face_t *face);
unsigned int hb_ot_var_named_instance_get_design_coords(hb_face_t *face,
    unsigned int instance_index, unsigned int *coords_length, float *coords);
hb_draw_funcs_t *hb_draw_funcs_create(void);
void hb_draw_funcs_set_move_to_func(hb_draw_funcs_t *dfuncs, hb_draw_move_to_func_t func,
    void *user_data, hb_destroy_func_t destroy);
void hb_draw_funcs_set_line_to_func(hb_draw_funcs_t *dfuncs, hb_draw_line_to_func_t func,
    void *user_data, hb_destroy_func_t destroy);
void hb_draw_funcs_set_quadratic_to_func(hb_draw_funcs_t *dfuncs,
    hb_draw_quadratic_to_func_t func, void *user_data, hb_destroy_func_t destroy);
void hb_draw_funcs_set_cubic_to_func(hb_draw_funcs_t *dfuncs, hb_draw_cubic_to_func_t func,
    void *user_data, hb_destroy_func_t destroy);
void hb_draw_funcs_set_close_path_func(hb_draw_funcs_t *dfuncs,
    hb_draw_close_path_func_t func, void *user_data, hb_destroy_func_t destroy);
void hb_draw_funcs_make_immutable(hb_draw_funcs_t *dfuncs);
]])

-- The library by its development name, else by its run-time name.
local found, hb = pcall(ffi.load, "harfbuzz")
if not found then
    hb = ffi.load("libharfbuzz.so.0")
end

-- Callbacks into Lua must not run from compiled code.
jit.off()

local MAX_SIZE = 1024 * 1024
local MAX_INSTANCES = 8

-- `value` with nine significant digits. O(1).
local function number(value)
    return string.format("%.9g", value)
end

-- The lines the drawing callbacks append to, one glyph at a time.
local lines = {}

local function append(line)
    lines[#lines + 1] = line
end

local draw_funcs = hb.hb_draw_funcs_create()
hb.hb_draw_funcs_set_move_to_func(draw_funcs, function(_, _, _, x, y)
    append("M " .. number(x) .. " " .. number(y))
end, nil, nil)
hb.hb_draw_funcs_set_line_to_func(draw_funcs, function(_, _, _, x, y)
    append("L " .. number(x) .. " " .. number(y))
end, nil, nil)
hb.hb_draw_funcs_set_quadratic_to_func(draw_funcs, function(_, _, _, x1, y1, x, y)
    append(table.concat({ "Q", number(x1), number(y1), number(x), number(y) }, " "))
end, nil, nil)
hb.hb_draw_funcs_set_cubic_to_func(draw_funcs, function(_, _, _, x1, y1, x2, y2, x, y)
    append(table.concat(
        { "C", number(x1), number(y1), number(x2), number(y2), number(x), number(y) }, " "))
end, nil, nil)
hb.hb_draw_funcs_set_close_path_func(draw_funcs, function()
    append("Z")
end, nil, nil)
hb.hb_draw_funcs_make_immutable(draw_funcs)

-- The face's axes, each {tag, min, default, max}. O(a) for a axes.
local function axes(face)
    local found = {}
    local info = ffi.new("hb_ot_var_axis_info_t[1]")
    local count = ffi.new("unsigned int[1]")
    for index = 0, hb.hb_ot_var_get_axis_count(face) - 1 do
        count[0] = 1
        hb.hb_ot_var_get_axis_infos(face, index, count, info)
        found[#found + 1] = {
            tag = info[0].tag,
            min = info[0].min_value,
            default = info[0].default_value,
            max = info[0].max_value,
        }
    end
    return found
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

-- Whether `face` has the table `tag`. O(1).
local function has_table(face, tag)
    local a, b, c, d = tag:byte(1, 4)
    local blob = hb.hb_face_reference_table(face, ((a * 256 + b) * 256 + c) * 256 + d)
    local length = hb.hb_blob_get_length(blob)
    hb.hb_blob_destroy(blob)
    return length > 0
end

-- Appends every glyph of `face` at every location to `out`, or an error
-- line when HarfBuzz draws none of its glyphs. O(l × g × s) for l
-- locations, g glyphs, and s segments per glyph.
local function dump_face(face, out)
    local glyphs = hb.hb_face_get_glyph_count(face)
    local font = hb.hb_font_create(face)
    local drawn = false
    local start = #out
    local origins = has_table(face, "VORG")
        or has_table(face, "vmtx") and has_table(face, "glyf")
    local x, y = ffi.new("int32_t[1]"), ffi.new("int32_t[1]")
    for _, location in ipairs(locations(face)) do
        local settings = {}
        local variations = ffi.new("hb_variation_t[?]", math.max(#location, 1))
        for index, setting in ipairs(location) do
            variations[index - 1].tag = setting[1]
            variations[index - 1].value = setting[2]
            settings[index] = string.format("%08x=%s", setting[1], number(setting[2]))
        end
        hb.hb_font_set_variations(font, variations, #location)
        out[#out + 1] = ("location " .. table.concat(settings, " "))
        for glyph = 0, glyphs - 1 do
            lines = {}
            local outline = hb.hb_font_draw_glyph_or_fail(font, glyph, draw_funcs, nil) ~= 0
            out[#out + 1] = "glyph " .. glyph .. " "
                .. number(hb.hb_font_get_glyph_h_advance(font, glyph))
            if origins then
                hb.hb_font_get_glyph_v_origin(font, glyph, x, y)
                out[#out + 1] = "origin " .. y[0]
            end
            if outline then
                drawn = true
                for _, line in ipairs(lines) do
                    out[#out + 1] = line
                end
            else
                out[#out + 1] = "error HarfBuzz has no outline for the glyph"
            end
        end
    end
    hb.hb_font_destroy(font)
    if not drawn then
        for index = #out, start + 1, -1 do
            out[index] = nil
        end
        out[#out + 1] = "error HarfBuzz draws none of its glyphs"
    end
end

-- Writes the reference of the font file `path`. O(faces × dump_face).
local function dump(path, out_path)
    local out = {}
    local blob = hb.hb_blob_create_from_file_or_fail(path)
    local faces = blob ~= nil and hb.hb_face_count(blob) or 0
    if faces == 0 then
        out[#out + 1] = "face 0"
        out[#out + 1] = "error HarfBuzz finds no face"
    end
    for index = 0, faces - 1 do
        local face = hb.hb_face_create(blob, index)
        out[#out + 1] = "face " .. index
        dump_face(face, out)
        hb.hb_face_destroy(face)
    end
    if blob ~= nil then
        hb.hb_blob_destroy(blob)
    end
    local file = assert(io.open(out_path, "w"))
    file:write(table.concat(out, "\n"), "\n")
    file:close()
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
local out_dir = assert(arg[1], "usage: outline-reference.lua OUT NAME=DIR...")
for index = 2, #arg do
    local name, directory = arg[index]:match("^([^=]+)=(.*)$")
    assert(name, "an argument is not NAME=DIR: " .. arg[index])
    assert(succeeds("mkdir -p " .. quoted(out_dir .. "/" .. name)),
        "cannot create " .. out_dir .. "/" .. name)
    for _, file in ipairs(font_files(directory)) do
        dump(directory .. "/" .. file, out_dir .. "/" .. name .. "/" .. file .. ".txt")
    end
end
