# Покрокова інструкція з додавання нових блоків та предметів (`ADDING_BLOCKS.md`)

Цей документ описує декларативний процес додавання нових воксельних блоків, індустріальних машин, текстур та рецептів крафту до рушія **Voxel Industrial Engine**.

---

## 1. Швидка декларативна реєстрація блоку (`src/voxel/registry.rs`)

Найпростіший спосіб зареєструвати новий блок у таблиці `BlockRegistry` — викликати функцію `register_block` або макрос `register_blocks!`:

```rust
use crate::voxel::registry::{register_block, BlockDef, FaceTextures};

register_block(BlockDef {
    id: 71,
    name: "Advanced Machine Casing",
    textures: FaceTextures::all("machine_casing.png"),
    is_opaque: true,
    light_emission: 0,
    hardness: 3.5,
});
```

### Варіанти конфігурації граней (`FaceTextures`):

1. **Однакова текстура на всіх 6 гранях:**
   ```rust
   FaceTextures::all("machine_casing.png")
   ```
2. **Окремий верх, низ та 4 бічні сторони (наприклад, трава, пісковик, TNT):**
   ```rust
   FaceTextures::top_bottom_sides("grass_top.png", "dirt.png", "grass_side.png")
   ```
3. **Колона / стовбур дерева (верх+низ однакові, боки однакові):**
   ```rust
   FaceTextures::pillar("log_oak_top.png", "log_oak.png")
   ```
4. **Спрямована індустріальна машина з передньою панеллю (підтримує обертання `Facing 0..=3`):**
   ```rust
   FaceTextures::machine(
       "furnace_top.png",
       "furnace_side.png",
       "macerator_front.png",
       "iron_block.png",
   )
   ```

---

## 2. Додавання константи `BlockId` та текстури у 2D Texture Array

Якщо блок має з'являтися у генерації світу, NEI-каталозі (`ALL_ITEMS`) та рендеритися через GPU `texture_2d_array<f32>`:

### Крок 2.1. Оголосіть `BlockId` у `src/voxel/chunk.rs`
1. Додайте константу ID (у діапазоні `1..=254`, оскільки молодші 8 бітів `u16` зберігають базовий ID, біти `8..=11` — рівень рідини, біти `12..=13` — `Facing`, а біт `15` — `ACTIVE_MACHINE_FLAG`):
   ```rust
   pub const ADVANCED_MACHINE_CASING: BlockId = 71;
   ```
2. Додайте константу до масиву `ALL_ITEMS` (щоб блок автоматично з'явився у бічній панелі **NEI Item & Recipe Browser**).
3. Додайте назву у `block_name(id)` та базовий колір у `block_color(id)`.
4. Якщо блок можна встановлювати у світі ПКМ — додайте його ID у `is_placeable(id)`.

### Крок 2.2. Покладіть PNG-текстуру у `assets/textures/blocks/`
1. Покладіть файл `16x16` PNG (наприклад, `assets/textures/blocks/machine_casing.png`).
   - Завантажувач `src/render/texture.rs` автоматично нормалізує будь-який розмір до `16x16` (`FilterType::Nearest`) та згенерує повний ланцюжок із 5 рівнів Mipmap (`16x16 -> 8x8 -> 4x4 -> 2x2 -> 1x1`).
2. Додайте шар у `enum TextureLayer` (`src/voxel/blocks.rs`), збільште `TOTAL_LAYERS` та вкажіть відповідність у `get_face_texture(raw_id, face)`.

---

## 3. Додавання рецептів крафту, переплавки або подрібнення (`src/crafting/mod.rs`)

Відкрийте `RecipeRegistry::new()` у `src/crafting/mod.rs` та додайте потрібний варіант `Recipe`:

- **Формовий крафт (`2x2` у інвентарі або `3x3` на верстаку):**
  ```rust
  Recipe::CraftingShaped {
      width: 3,
      height: 3,
      inputs: vec![
          Some(STEEL_INGOT), Some(IRON_INGOT),  Some(STEEL_INGOT),
          Some(IRON_INGOT),  Some(CABLE),       Some(IRON_INGOT),
          Some(STEEL_INGOT), Some(IRON_INGOT),  Some(STEEL_INGOT),
      ],
      output: ItemStack { id: ADVANCED_MACHINE_CASING, count: 1 },
  }
  ```
- **Безформовий крафт (`CraftingShapeless`):**
  ```rust
  Recipe::CraftingShapeless {
      inputs: vec![COPPER_DUST, COPPER_DUST, COPPER_DUST, TIN_DUST],
      output: ItemStack { id: BRONZE_DUST, count: 4 },
  }
  ```
- **Подрібнення у дробарці (`Recipe::Macerating`):**
  ```rust
  Recipe::Macerating {
      input_id: IRON_ORE,
      output: ItemStack { id: CRUSHED_IRON_ORE, count: 2 },
      cook_time_ticks: 300,
  }
  ```

Усі додані рецепти автоматично відображаються у **NEI Recipe & Usage Browser** (ЛКМ по предмету — рецепти створення, ПКМ — де предмет використовується, СКМ — видати `x16` у креативі).

---

## 4. Налаштування сторін (`MachineSides`) та слотів апгрейдів (`upgrades`)

Кожна індустріальна машина у `src/sim/machines/` та `src/sim/energy_net.rs` містить:
```rust
pub sides: MachineSides,
pub upgrades: [Option<ItemStack>; 4],
```
- **`MachineSides`** зберігає режим для всіх 6 граней (`Down, Up, North, South, West, East`): `SideMode::Disabled` (сірий), `SideMode::Input` (синій), `SideMode::Output` (помаранчевий), `SideMode::Both`.
- **`UpgradeStats::from_slots(&self.upgrades)`** автоматично розраховує ефекти встановлених модулів:
  - `EJECTOR_UPGRADE`: автоматично виштовхує готову продукцію у сусідню скриню з будь-якої сторони, позначеної як `SideMode::Output`.
  - `OVERCLOCKER_UPGRADE`: множить тривалість циклу на `0.8^n`, а споживання енергії `EU/t` на `1.3^n`.
  - `ENERGY_STORAGE_UPGRADE`: додає `+10,000 EU` до внутрішнього буфера машини за кожен модуль.
