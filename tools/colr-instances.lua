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
-- compares whole pictures.
--
-- An extreme whose instance fails is stood in for, glyph by glyph, where
-- a rotation explains it: an angle past F2DOT14's ±360° equals one a whole
-- turn back. For each glyph of which exactly one paint rotation varies
-- along the axis, its angle is unwound from HarfBuzz's paint transforms at
-- 64 steps from the default to the extreme, and the axis value at which
-- it has turned one whole turn back from its angle at the extreme, else
-- two, is found by bisection; the instance there, written as above, stands
-- in for the extreme for every still uncovered glyph it draws as the
-- variable font draws it at the extreme. OUT/stand-ins.txt lists each such
-- pairing on a line, and is empty without any:
--
--     TAG=EXTREME TAG=VALUE GLYPH...
--
-- When the stand-ins leave a glyph uncovered, the extreme is replaced by
-- the halfway value, and one whose halfway value fails too is skipped;
-- both are printed.

local ffi = require("ffi")

ffi.cdef([[
typedef struct hb_blob_t hb_blob_t;
typedef struct hb_face_t hb_face_t;
typedef struct hb_font_t hb_font_t;
typedef struct hb_subset_input_t hb_subset_input_t;
typedef struct hb_paint_funcs_t hb_paint_funcs_t;
typedef struct hb_raster_paint_t hb_raster_paint_t;
typedef struct hb_raster_image_t hb_raster_image_t;
typedef void (*hb_destroy_func_t)(void *);
typedef void (*hb_paint_push_transform_func_t)(hb_paint_funcs_t *funcs, void *paint_data,
    float xx, float yx, float xy, float yy, float dx, float dy, void *user_data);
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
void hb_font_paint_glyph(hb_font_t *font, uint32_t glyph, hb_paint_funcs_t *pfuncs,
    void *paint_data, unsigned int palette_index, uint32_t foreground);
hb_paint_funcs_t *hb_paint_funcs_create(void);
void hb_paint_funcs_set_push_transform_func(hb_paint_funcs_t *funcs,
    hb_paint_push_transform_func_t func, void *user_data, hb_destroy_func_t destroy);
void hb_paint_funcs_make_immutable(hb_paint_funcs_t *funcs);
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

-- The samples an angle is unwound from, each step turning it by less than
-- half a turn, and the bisection steps that find an axis value.
local STEPS, BISECTIONS = 64, 60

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

-- Whether `glyph` draws alike in fonts `a` and `b`, both at scale
-- 64 × PPEM. O(pixels).
local function glyph_alike(a, b, glyph)
    local x, y = draw(a, glyph), draw(b, glyph)
    if #x ~= #y then
        return false
    end
    local differing = 0
    for pixel = 1, #x, 4 do
        for channel = 0, 3 do
            if math.abs(x:byte(pixel + channel) - y:byte(pixel + channel)) > MAX_STEP then
                differing = differing + 1
                break
            end
        end
    end
    return differing <= MAX_DIFFERING
end

-- A font of `face` with axis `tag` at `value` and the others at their
-- defaults, at scale 64 × PPEM. O(1).
local function varied_font(face, tag, value)
    local font = hb.hb_font_create(face)
    local setting = ffi.new("hb_variation_t[1]", { { tag, value } })
    hb.hb_font_set_variations(font, setting, 1)
    hb.hb_font_set_scale(font, 64 * PPEM, 64 * PPEM)
    return font
end

-- Calls `use` with a font of the font file `blob` at scale 64 × PPEM and
-- its glyph count, and returns what it returns. O(use).
local function with_instance(blob, use)
    local face = hb.hb_face_create(blob, 0)
    local font = hb.hb_font_create(face)
    hb.hb_font_set_scale(font, 64 * PPEM, 64 * PPEM)
    local result = use(font, hb.hb_face_get_glyph_count(face))
    hb.hb_font_destroy(font)
    hb.hb_face_destroy(face)
    return result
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

-- The instance of `face` at `tag` = `value`, as a blob, when HarfBuzz makes
-- one that draws every glyph as `face` draws it there, else nil.
-- O(font size + g × pixels) for g glyphs.
local function faithful_instance(face, tag, value)
    local blob = instance(face, tag, value)
    if blob == nil then
        return nil
    end
    local glyphs = hb.hb_face_get_glyph_count(face)
    local varied = varied_font(face, tag, value)
    local alike = with_instance(blob, function(instanced, count)
        if count ~= glyphs then
            return false
        end
        for glyph = 0, glyphs - 1 do
            if not glyph_alike(varied, instanced, glyph) then
                return false
            end
        end
        return true
    end)
    hb.hb_font_destroy(varied)
    if not alike then
        hb.hb_blob_destroy(blob)
        return nil
    end
    return blob
end

-- The transforms HarfBuzz paints the glyph being read with, each the
-- linear part of its matrix.
local transforms
local paint_funcs = hb.hb_paint_funcs_create()
hb.hb_paint_funcs_set_push_transform_func(paint_funcs, function(_, _, xx, yx, xy, yy)
    transforms[#transforms + 1] = { xx, yx, xy, yy }
end, nil, nil)
hb.hb_paint_funcs_make_immutable(paint_funcs)

-- The paint transforms of `glyph` of `font`, each its angle in degrees
-- when it is a rotation, else false. O(p) for p paint operations.
local function rotations(font, glyph)
    transforms = {}
    hb.hb_font_paint_glyph(font, glyph, paint_funcs, nil, 0, 0xff000000)
    local angles = {}
    for index, m in ipairs(transforms) do
        local xx, yx, xy, yy = m[1], m[2], m[3], m[4]
        local rotation = math.abs(xx - yy) < 1e-4 and math.abs(yx + xy) < 1e-4
            and math.abs(xx * xx + yx * yx - 1) < 1e-4
        angles[index] = rotation and math.deg(math.atan2(yx, xx))
    end
    return angles
end
-- Lua callbacks must not run from compiled code.
jit.off(rotations)

-- `degrees` brought into (−180, 180]. O(1).
local function wrapped(degrees)
    return degrees - 360 * math.ceil((degrees - 180) / 360)
end

-- `value` rounded to single precision, as HarfBuzz and tests/color.rs
-- take axis values. O(1).
local function single(value)
    return tonumber(ffi.new("float", value))
end

-- The values of axis `tag` between `default` and `extreme` at which the
-- one rotation of `glyph` that varies along the axis has turned one whole
-- turn back from its angle at `extreme`, then two, and so on while the
-- axis reaches; none when no rotation, or more than one, varies.
-- O((STEPS + k × BISECTIONS) × p) for p paint operations and k turns.
local function equal_turns(face, tag, default, extreme, glyph)
    local font = hb.hb_font_create(face)
    local setting = ffi.new("hb_variation_t[1]")
    local function angles_at(value)
        setting[0].tag, setting[0].value = tag, value
        hb.hb_font_set_variations(font, setting, 1)
        return rotations(font, glyph)
    end
    -- Each rotation's angle at every sample, as read and unwound.
    local values, read, unwound = { [0] = default }, { [0] = angles_at(default) }, {}
    local tracks = {}
    for index, angle in pairs(read[0]) do
        if angle then
            tracks[#tracks + 1] = index
        end
    end
    for _, index in ipairs(tracks) do
        unwound[index] = { [0] = read[0][index] }
    end
    local consistent = true
    for step = 1, STEPS do
        values[step] = default + (extreme - default) * step / STEPS
        read[step] = angles_at(values[step])
        for _, index in ipairs(tracks) do
            local angle = read[step][index]
            if #read[step] ~= #read[0] or not angle then
                consistent = false
                break
            end
            unwound[index][step] = unwound[index][step - 1]
                + wrapped(angle - read[step - 1][index])
        end
        if not consistent then
            break
        end
    end
    local varying = {}
    for _, index in ipairs(tracks) do
        if consistent and math.abs(unwound[index][STEPS] - unwound[index][0]) > 1e-3 then
            varying[#varying + 1] = index
        end
    end
    local found = {}
    if #varying == 1 then
        local index = varying[1]
        local track = unwound[index]
        local turned = track[STEPS] - track[0]
        local sign = turned > 0 and 1 or -1
        for turns = 1, math.floor(math.abs(turned) / 360) do
            local target = track[STEPS] - sign * 360 * turns
            for step = 0, STEPS - 1 do
                if (track[step] - target) * (track[step + 1] - target) <= 0 then
                    -- Bisection, each angle unwound from this sample's.
                    local low, high = values[step], values[step + 1]
                    local function off(value)
                        local angle = angles_at(value)[index]
                        return track[step] + wrapped(angle - read[step][index]) - target
                    end
                    local low_off = off(low)
                    for _ = 1, low_off == 0 and 0 or BISECTIONS do
                        local middle = (low + high) / 2
                        local middle_off = off(middle)
                        if (middle_off < 0) == (low_off < 0) then
                            low, low_off = middle, middle_off
                        else
                            high = middle
                        end
                    end
                    found[#found + 1] = single(low_off == 0 and low or (low + high) / 2)
                    break
                end
            end
        end
    end
    hb.hb_font_destroy(font)
    return found
end

-- Stand-ins for the instance of `face` at `extreme` of axis `tag`: for each
-- glyph not yet covered that one rotation turns, the first value of
-- equal_turns whose faithful instance draws that glyph as the variable font
-- draws it at `extreme`, covering every glyph it so draws. Each is
-- {value, blob, glyphs}; nil when they leave a glyph uncovered.
-- O(g × (equal_turns + v × pixels) + v × faithful_instance) for g glyphs
-- and v values tried.
local function stand_ins(face, tag, default, extreme)
    local glyphs = hb.hb_face_get_glyph_count(face)
    local varied = varied_font(face, tag, extreme)
    local uncovered, left, found = {}, glyphs, {}
    for glyph = 0, glyphs - 1 do
        uncovered[glyph] = true
    end
    for glyph = 0, glyphs - 1 do
        local turns = uncovered[glyph] and equal_turns(face, tag, default, extreme, glyph) or {}
        for _, value in ipairs(turns) do
            local blob = faithful_instance(face, tag, value)
            local covered = blob and with_instance(blob, function(instanced)
                local list = {}
                if glyph_alike(varied, instanced, glyph) then
                    for other = 0, glyphs - 1 do
                        if uncovered[other] and glyph_alike(varied, instanced, other) then
                            list[#list + 1] = other
                        end
                    end
                end
                return list
            end) or {}
            if #covered > 0 then
                for _, other in ipairs(covered) do
                    uncovered[other] = nil
                end
                left = left - #covered
                found[#found + 1] = { value = value, blob = blob, glyphs = covered }
                break
            end
            if blob then
                hb.hb_blob_destroy(blob)
            end
        end
    end
    hb.hb_font_destroy(varied)
    if left > 0 then
        for _, stand_in in ipairs(found) do
            hb.hb_blob_destroy(stand_in.blob)
        end
        return nil
    end
    return found
end

-- Writes the font file `blob` to `path` and frees it. O(font size).
local function write_blob(blob, path)
    local length = ffi.new("unsigned int[1]")
    local data = hb.hb_blob_get_data(blob, length)
    local file = assert(io.open(path, "wb"))
    file:write(ffi.string(data, length[0]))
    file:close()
    hb.hb_blob_destroy(blob)
end

-- The four bytes of `tag` as text. O(1).
local function tag_text(tag)
    return string.char(
        bit.band(bit.rshift(tag, 24), 255), bit.band(bit.rshift(tag, 16), 255),
        bit.band(bit.rshift(tag, 8), 255), bit.band(tag, 255))
end

-- `tag` = `value` as a file name stem and a stand-in record write it.
-- O(1).
local function location(tag, value)
    return string.format("%s=%.9g", tag_text(tag), value)
end

-- `text` quoted for the shell. O(n) for n bytes.
local function quoted(text)
    return "'" .. text:gsub("'", "'\\''") .. "'"
end

-- Writes an instance at each axis's extremes, else stand-ins or halfway.
-- O(a × stand_ins) for a axes.
local font_path, out = arg[1], arg[2]
assert(font_path and out, "usage: colr-instances.lua FONT OUT")
local status = os.execute("mkdir -p " .. quoted(out))
assert(status == 0 or status == true, "cannot create " .. out)
local blob = hb.hb_blob_create_from_file_or_fail(font_path)
assert(blob ~= nil, "cannot read " .. font_path)
local face = hb.hb_face_create(blob, 0)
local info = ffi.new("hb_ot_var_axis_info_t[1]")
local count = ffi.new("unsigned int[1]")
local records = {}
for index = 0, hb.hb_ot_var_get_axis_count(face) - 1 do
    count[0] = 1
    hb.hb_ot_var_get_axis_infos(face, index, count, info)
    local tag, default = info[0].tag, info[0].default_value
    for _, extreme in ipairs({ info[0].min_value, info[0].max_value }) do
        if extreme ~= default then
            local name = location(tag, extreme)
            local faithful = faithful_instance(face, tag, extreme)
            local found = not faithful and stand_ins(face, tag, default, extreme)
            if faithful then
                write_blob(faithful, out .. "/" .. name .. ".ttf")
            elseif found then
                for _, stand_in in ipairs(found) do
                    local stand_in_name = location(tag, stand_in.value)
                    write_blob(stand_in.blob, out .. "/" .. stand_in_name .. ".ttf")
                    records[#records + 1] = name .. " " .. stand_in_name .. " "
                        .. table.concat(stand_in.glyphs, " ")
                    print(name .. " stands in through " .. stand_in_name .. " for "
                        .. #stand_in.glyphs .. " glyphs")
                end
            else
                print(name .. " has no static instance that draws alike")
                local halfway = single((extreme + default) / 2)
                local fallback = faithful_instance(face, tag, halfway)
                if fallback then
                    write_blob(fallback, out .. "/" .. location(tag, halfway) .. ".ttf")
                else
                    print(location(tag, halfway) .. " has no static instance that draws alike")
                end
            end
        end
    end
end
local file = assert(io.open(out .. "/stand-ins.txt", "w"))
file:write(table.concat(records, "\n"), #records > 0 and "\n" or "")
file:close()
hb.hb_face_destroy(face)
hb.hb_blob_destroy(blob)
