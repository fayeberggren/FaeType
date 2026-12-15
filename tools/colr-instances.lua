-- Writes HarfBuzz's static instances of a variable COLRv1 font for
-- tests/color.rs.
--
-- Usage: luajit tools/colr-instances.lua FONT OUT
--
-- For each axis of FONT, at its minimum and at its maximum with the other
-- axes at their defaults, writes OUT/TAG=VALUE.ttf: the system
-- libharfbuzz-subset's full instance at that location, every glyph and
-- table kept, its COLR paints with their deltas applied, and every simple
-- glyph flagged as overlapping, as a static instance's outlines may
-- overlap. VALUE is the user coordinate with nine significant digits.
--
-- HarfBuzz instances a value a static table cannot hold, such as a stop
-- offset past F2DOT14's range, by clamping it, so an instance is written
-- only when libharfbuzz-raster draws each of its glyphs as it draws the
-- variable font there: at 40 px per em, on a canvas from 2 em left of and
-- below the origin to 3 em right of and above it, at most 2 pixels may
-- differ by more than 6/255 in a channel. A glyph reaching past the
-- canvas, as the ±90° skews do, is compared within it; tests/color.rs
-- compares whole pictures. An extreme whose instance fails is replaced by
-- the halfway value, and one whose halfway value fails too is skipped;
-- both are printed.

local ffi = require("ffi")

ffi.cdef([[
typedef struct hb_blob_t hb_blob_t;
typedef struct hb_face_t hb_face_t;
typedef struct hb_font_t hb_font_t;
typedef struct hb_subset_input_t hb_subset_input_t;
typedef struct hb_raster_paint_t hb_raster_paint_t;
typedef struct hb_raster_image_t hb_raster_image_t;
typedef struct { uint32_t tag; float value; } hb_variation_t;
typedef struct {
    int x_origin, y_origin;
    unsigned int width, height;
    unsigned int stride;
} hb_raster_extents_t;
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

hb_blob_t *hb_blob_create_from_file_or_fail(const char *file_name);
const char *hb_blob_get_data(hb_blob_t *blob, unsigned int *length);
void hb_blob_destroy(hb_blob_t *blob);
hb_face_t *hb_face_create(hb_blob_t *blob, unsigned int index);
hb_blob_t *hb_face_reference_blob(hb_face_t *face);
unsigned int hb_face_get_glyph_count(const hb_face_t *face);
void hb_face_destroy(hb_face_t *face);
hb_font_t *hb_font_create(hb_face_t *face);
void hb_font_destroy(hb_font_t *font);
void hb_font_set_scale(hb_font_t *font, int x_scale, int y_scale);
void hb_font_set_variations(hb_font_t *font, const hb_variation_t *variations,
    unsigned int variations_length);
unsigned int hb_ot_var_get_axis_count(hb_face_t *face);
unsigned int hb_ot_var_get_axis_infos(hb_face_t *face, unsigned int start_offset,
    unsigned int *axes_count, hb_ot_var_axis_info_t *axes_array);

hb_subset_input_t *hb_subset_input_create_or_fail(void);
void hb_subset_input_keep_everything(hb_subset_input_t *input);
unsigned int hb_subset_input_get_flags(hb_subset_input_t *input);
void hb_subset_input_set_flags(hb_subset_input_t *input, unsigned int value);
int hb_subset_input_pin_all_axes_to_default(hb_subset_input_t *input, hb_face_t *face);
int hb_subset_input_pin_axis_location(hb_subset_input_t *input, hb_face_t *face,
    uint32_t axis_tag, float axis_value);
void hb_subset_input_destroy(hb_subset_input_t *input);
hb_face_t *hb_subset_or_fail(hb_face_t *source, const hb_subset_input_t *input);

hb_raster_paint_t *hb_raster_paint_create_or_fail(void);
void hb_raster_paint_set_extents(hb_raster_paint_t *paint, const hb_raster_extents_t *extents);
void hb_raster_paint_set_transform(hb_raster_paint_t *paint, float xx, float yx, float xy,
    float yy, float dx, float dy);
void hb_raster_paint_set_scale_factor(hb_raster_paint_t *paint, float x_scale_factor,
    float y_scale_factor);
void hb_raster_paint_set_foreground(hb_raster_paint_t *paint, uint32_t foreground);
void hb_raster_paint_glyph(hb_raster_paint_t *paint, hb_font_t *font, uint32_t glyph);
hb_raster_image_t *hb_raster_paint_render(hb_raster_paint_t *paint);
const uint8_t *hb_raster_image_get_buffer(const hb_raster_image_t *image);
void hb_raster_image_get_extents(const hb_raster_image_t *image, hb_raster_extents_t *extents);
void hb_raster_image_destroy(hb_raster_image_t *image);
]])

-- A library by its development name, else by its run-time name.
local function library(name)
    local found, loaded = pcall(ffi.load, name)
    if found then
        return loaded
    end
    return ffi.load("lib" .. name .. ".so.0")
end

local hb = library("harfbuzz")
local subset = library("harfbuzz-subset")
local raster = library("harfbuzz-raster")

-- hb_subset_flags_t's HB_SUBSET_FLAGS_SET_OVERLAPS_FLAG.
local SET_OVERLAPS_FLAG = 0x10

-- The size of the comparison drawings in pixels per em, the canvas's
-- reach left of and below the origin and right of and above it in ems,
-- the most a channel of a matching pixel may differ by, and the most
-- pixels of a glyph that may differ by more.
local PPEM, BEFORE, AFTER, MAX_STEP, MAX_DIFFERING = 40, 2, 3, 6, 2

local paint = raster.hb_raster_paint_create_or_fail()
assert(paint ~= nil, "no memory for a raster paint context")
local canvas = ffi.new("hb_raster_extents_t[1]")
local drawn = ffi.new("hb_raster_extents_t[1]")

-- `glyph` of `font`, whose scale is 64 × PPEM, drawn on the canvas, as
-- premultiplied BGRA bytes. O(pixels).
local function draw(font, glyph)
    local side = (BEFORE + AFTER) * PPEM
    canvas[0].x_origin, canvas[0].y_origin = -BEFORE * PPEM, -BEFORE * PPEM
    canvas[0].width, canvas[0].height, canvas[0].stride = side, side, 4 * side
    raster.hb_raster_paint_set_transform(paint, 1, 0, 0, 1, 0, 0)
    raster.hb_raster_paint_set_scale_factor(paint, 64, 64)
    raster.hb_raster_paint_set_foreground(paint, 0x000000ff)
    raster.hb_raster_paint_set_extents(paint, canvas)
    raster.hb_raster_paint_glyph(paint, font, glyph)
    local image = raster.hb_raster_paint_render(paint)
    assert(image ~= nil, "libharfbuzz-raster drew no image")
    raster.hb_raster_image_get_extents(image, drawn)
    local bytes = ffi.string(raster.hb_raster_image_get_buffer(image),
        drawn[0].stride * drawn[0].height)
    raster.hb_raster_image_destroy(image)
    return bytes
end

-- Whether every glyph of `instanced` draws as it does in `varied`.
-- O(g × pixels) for g glyphs.
local function draws_alike(varied, instanced, glyphs)
    for _, font in ipairs({ varied, instanced }) do
        hb.hb_font_set_scale(font, 64 * PPEM, 64 * PPEM)
    end
    for glyph = 0, glyphs - 1 do
        local a, b = draw(varied, glyph), draw(instanced, glyph)
        if #a ~= #b then
            return false
        end
        local differing = 0
        for pixel = 1, #a, 4 do
            for channel = 0, 3 do
                if math.abs(a:byte(pixel + channel) - b:byte(pixel + channel)) > MAX_STEP then
                    differing = differing + 1
                    break
                end
            end
        end
        if differing > MAX_DIFFERING then
            return false
        end
    end
    return true
end

-- The font file of the full instance of `face` with axis `tag` at `value`
-- and the others at their defaults, as a blob, or nil when HarfBuzz cannot
-- make it. O(font size).
local function instance(face, tag, value)
    local input = subset.hb_subset_input_create_or_fail()
    assert(input ~= nil, "no memory for a subset input")
    subset.hb_subset_input_keep_everything(input)
    subset.hb_subset_input_set_flags(input,
        bit.bor(subset.hb_subset_input_get_flags(input), SET_OVERLAPS_FLAG))
    local pinned = subset.hb_subset_input_pin_all_axes_to_default(input, face) ~= 0
        and subset.hb_subset_input_pin_axis_location(input, face, tag, value) ~= 0
    local result = pinned and subset.hb_subset_or_fail(face, input) or nil
    subset.hb_subset_input_destroy(input)
    if result == nil then
        return nil
    end
    local blob = hb.hb_face_reference_blob(result)
    hb.hb_face_destroy(result)
    return blob
end

-- Writes the instance of `face` at `tag` = `value` to `path` when HarfBuzz
-- makes one that draws as `face` does there, and returns whether it did.
-- O(font size + g × pixels) for g glyphs.
local function write_instance(face, tag, value, path)
    local blob = instance(face, tag, value)
    if blob == nil then
        return false
    end
    local varied = hb.hb_font_create(face)
    local setting = ffi.new("hb_variation_t[1]", { { tag, value } })
    hb.hb_font_set_variations(varied, setting, 1)
    local instanced_face = hb.hb_face_create(blob, 0)
    local instanced = hb.hb_font_create(instanced_face)
    local glyphs = hb.hb_face_get_glyph_count(face)
    local written = hb.hb_face_get_glyph_count(instanced_face) == glyphs
        and draws_alike(varied, instanced, glyphs)
    if written then
        local length = ffi.new("unsigned int[1]")
        local data = hb.hb_blob_get_data(blob, length)
        local file = assert(io.open(path, "wb"))
        file:write(ffi.string(data, length[0]))
        file:close()
    end
    hb.hb_font_destroy(instanced)
    hb.hb_face_destroy(instanced_face)
    hb.hb_font_destroy(varied)
    hb.hb_blob_destroy(blob)
    return written
end

-- The four bytes of `tag` as text. O(1).
local function tag_text(tag)
    return string.char(
        bit.band(bit.rshift(tag, 24), 255), bit.band(bit.rshift(tag, 16), 255),
        bit.band(bit.rshift(tag, 8), 255), bit.band(tag, 255))
end

-- `text` quoted for the shell. O(n) for n bytes.
local function quoted(text)
    return "'" .. text:gsub("'", "'\\''") .. "'"
end

-- Writes an instance at each axis's extremes, or halfway. O(a × (font size
-- + g × pixels)) for a axes and g glyphs.
local font_path, out = arg[1], arg[2]
assert(font_path and out, "usage: colr-instances.lua FONT OUT")
local status = os.execute("mkdir -p " .. quoted(out))
assert(status == 0 or status == true, "cannot create " .. out)
local blob = hb.hb_blob_create_from_file_or_fail(font_path)
assert(blob ~= nil, "cannot read " .. font_path)
local face = hb.hb_face_create(blob, 0)
local info = ffi.new("hb_ot_var_axis_info_t[1]")
local count = ffi.new("unsigned int[1]")
for index = 0, hb.hb_ot_var_get_axis_count(face) - 1 do
    count[0] = 1
    hb.hb_ot_var_get_axis_infos(face, index, count, info)
    local tag, default = info[0].tag, info[0].default_value
    for _, extreme in ipairs({ info[0].min_value, info[0].max_value }) do
        if extreme ~= default then
            for _, value in ipairs({ extreme, (extreme + default) / 2 }) do
                local name = string.format("%s=%.9g", tag_text(tag), value)
                if write_instance(face, tag, value, out .. "/" .. name .. ".ttf") then
                    break
                end
                print(name .. " has no static instance that draws alike")
            end
        end
    end
end
hb.hb_face_destroy(face)
hb.hb_blob_destroy(blob)
